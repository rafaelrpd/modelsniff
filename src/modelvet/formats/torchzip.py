"""PyTorch ``.pt``/``.pth``/``.ckpt`` files (zip container since 1.6).

A checkpoint is a zip with a pickle index (``archive/data.pkl``) plus tensor
payloads. An attacker can hide a second pickle under any name, so we do not
trust the entry name alone: every entry small enough to be a pickle is sniffed
by its first two bytes, and every candidate is disassembled.

Scanning is bounded by a total byte budget and an entry-count budget. Hitting a
budget produces ``PICKLE_SCAN_INCOMPLETE`` instead of silently skipping.
"""

from __future__ import annotations

import struct
import zipfile
import zlib
from pathlib import Path

from ..core import ModelParseError, Result, Severity
from .pickle_scan import MAX_PICKLE_BYTES, scan_bytes

__all__ = ["analyze", "MAX_ENTRIES", "MAX_TOTAL_SCAN_BYTES"]

# Budgets: module-level so tests (and callers) can lower them.
MAX_ENTRIES = 100_000
MAX_TOTAL_SCAN_BYTES = 512 * 1024 * 1024

_PICKLE_HEADERS = (b"\x80\x02", b"\x80\x03", b"\x80\x04", b"\x80\x05")
_NAME_SUFFIXES = (".pkl", ".pickle")

# Per-entry failures: encryption, unsupported compression, corrupt data.
_READ_ERRORS = (
    RuntimeError,
    NotImplementedError,
    zipfile.BadZipFile,
    zipfile.LargeZipFile,
    zlib.error,
    OSError,
    EOFError,
    ValueError,
)

_EOCD = b"PK\x05\x06"
_MAX_COMMENT_SCAN = 66_000


def _named_like_pickle(name: str) -> bool:
    lowered = name.lower()
    if lowered.endswith(_NAME_SUFFIXES):
        return True
    # a/data.pkl.bak, model.pickle.part, ...
    return ".pkl." in lowered or ".pickle." in lowered


def _sniff_pickle(zf: zipfile.ZipFile, info: zipfile.ZipInfo) -> bool:
    """True when the entry starts with a pickle protocol header."""
    if info.file_size < 2:
        return False
    try:
        with zf.open(info.filename) as handle:
            return handle.read(2) in _PICKLE_HEADERS
    except _READ_ERRORS:
        # Content cannot be inspected; only the name can classify it.
        return False


def _read_entry(zf: zipfile.ZipFile, name: str) -> bytes:
    """Read at most MAX_PICKLE_BYTES + 1 so a lying header cannot exhaust memory."""
    with zf.open(name) as handle:
        return handle.read(MAX_PICKLE_BYTES + 1)


def analyze(path: Path, size: int) -> Result:
    r = Result(path, size, "pytorch-zip")
    try:
        with zipfile.ZipFile(path) as zf:
            infos = zf.infolist()
            r.meta["entries"] = len(infos)
            _scan_entries(r, zf, infos)

            if infos:
                first = min(i.header_offset for i in infos)
                if first > 0:
                    r.add(
                        "ZIP_PREPENDED_DATA",
                        Severity.MEDIUM,
                        "%d bytes before the first zip entry" % first,
                    )
    except zipfile.BadZipFile as exc:
        raise ModelParseError("invalid zip: %s" % exc) from exc

    _check_zip_end(path, size, r)
    return r


def _scan_entries(r: Result, zf: zipfile.ZipFile, infos) -> None:
    if len(infos) > MAX_ENTRIES:
        r.add(
            "PICKLE_SCAN_INCOMPLETE",
            Severity.MEDIUM,
            "archive has %d entries; only the first %d were considered"
            % (len(infos), MAX_ENTRIES),
        )
        infos = infos[:MAX_ENTRIES]

    candidates = 0
    scanned_bytes = 0

    for info in infos:
        candidate = _named_like_pickle(info.filename)
        if not candidate:
            if info.file_size > MAX_PICKLE_BYTES:
                continue
            candidate = _sniff_pickle(zf, info)
        if not candidate:
            continue

        candidates += 1

        if info.file_size > MAX_PICKLE_BYTES:
            r.add(
                "PICKLE_TOO_LARGE",
                Severity.MEDIUM,
                "%s is too large to inspect (%d bytes)" % (info.filename, info.file_size),
            )
            continue

        if scanned_bytes + info.file_size > MAX_TOTAL_SCAN_BYTES:
            r.add(
                "PICKLE_SCAN_INCOMPLETE",
                Severity.MEDIUM,
                "stopped after %d bytes; %s and later entries were not inspected"
                % (scanned_bytes, info.filename),
            )
            break

        try:
            data = _read_entry(zf, info.filename)
        except _READ_ERRORS as exc:
            r.add(
                "PICKLE_UNREADABLE",
                Severity.MEDIUM,
                "%s: %s" % (info.filename, exc or exc.__class__.__name__),
            )
            continue

        if len(data) > MAX_PICKLE_BYTES:
            r.add(
                "PICKLE_TOO_LARGE",
                Severity.MEDIUM,
                "%s expands beyond the inspection limit" % info.filename,
            )
            continue

        scanned_bytes += len(data)
        _report_scan(r, info.filename, data)

    if candidates == 0:
        r.add("NO_PICKLE", Severity.LOW, "zip archive without a pickle index")


def _report_scan(r: Result, entry: str, data: bytes) -> None:
    scan = scan_bytes(data)
    if scan.dangerous:
        r.meta.setdefault("pickle_globals", []).extend(scan.dangerous[:10])
        r.add(
            "PICKLE_RCE",
            Severity.HIGH,
            "%s calls %s when loaded" % (entry, ", ".join(scan.dangerous[:4])),
        )
    if scan.unknown:
        r.meta.setdefault("unknown_globals", []).extend(scan.unknown[:10])
        r.add(
            "PICKLE_UNKNOWN_GLOBAL",
            Severity.MEDIUM,
            "%s calls non-allowlisted global(s): %s" % (entry, ", ".join(scan.unknown[:4])),
        )
    if scan.third_party:
        r.meta.setdefault("third_party_globals", []).extend(scan.third_party[:10])
        r.add(
            "PICKLE_THIRD_PARTY_GLOBAL",
            Severity.LOW,
            "%s calls known third-party global(s): %s"
            % (entry, ", ".join(scan.third_party[:4])),
        )
    if scan.trusted:
        r.meta.setdefault("trusted_globals", []).extend(scan.trusted[:20])
    if scan.skipped_segments:
        r.meta["skipped_segments"] = scan.skipped_segments[:10]
    if scan.error:
        r.add("PICKLE_UNREADABLE", Severity.MEDIUM, "%s: %s" % (entry, scan.error))
    if scan.truncated:
        r.add(
            "PICKLE_TRUNCATED",
            Severity.MEDIUM,
            "%s exceeds the inspection limit; the scan may be incomplete" % entry,
        )


def _check_zip_end(path: Path, size: int, r: Result) -> None:
    """A zip ends with EOCD + optional comment; anything after is extra."""
    with open(path, "rb") as f:
        f.seek(max(0, size - _MAX_COMMENT_SCAN))
        tail = f.read()
    pos = tail.rfind(_EOCD)
    if pos < 0:
        r.add("ZIP_EOCD_MISSING", Severity.LOW, "end-of-central-directory record not found")
        return
    if pos + 22 > len(tail):
        r.add("ZIP_EOCD_TRUNCATED", Severity.MEDIUM, "truncated end-of-central-directory record")
        return
    comment_len = struct.unpack("<H", tail[pos + 20 : pos + 22])[0]
    end = max(0, size - _MAX_COMMENT_SCAN) + pos + 22 + comment_len
    trailing = size - end
    if trailing > 0:
        r.add("TRAILING_DATA", Severity.MEDIUM, "%d bytes after the zip trailer" % trailing)
        from ..pe import find_elf, find_pe

        for finder, label, code in (
            (find_pe, "PE", "EMBEDDED_PE"),
            (find_elf, "ELF", "EMBEDDED_ELF"),
        ):
            hits = finder(path, end, size)
            if hits:
                r.add(code, Severity.HIGH, "embedded %s executable at offset %d" % (label, hits[0]))
                break
