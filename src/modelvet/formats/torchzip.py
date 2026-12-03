"""PyTorch ``.pt``/``.pth``/``.ckpt`` files (zip container since 1.6)."""

from __future__ import annotations

import struct
import zipfile
from pathlib import Path

from ..core import ModelParseError, Result, Severity
from .pickle_scan import MAX_PICKLE_BYTES, scan_bytes

__all__ = ["analyze"]

_EOCD = b"PK\x05\x06"
_MAX_COMMENT_SCAN = 66_000


def analyze(path: Path, size: int) -> Result:
    r = Result(path, size, "pytorch-zip")
    try:
        with zipfile.ZipFile(path) as zf:
            infos = zf.infolist()
            names = [i.filename for i in infos]
            r.meta["entries"] = len(names)

            pickles = [i for i in infos if i.filename.endswith((".pkl", ".pickle"))]
            if not pickles:
                r.add("NO_PICKLE", Severity.LOW, "zip archive without a pickle index")

            for info in pickles[:4]:
                if info.file_size > MAX_PICKLE_BYTES:
                    r.add(
                        "PICKLE_TOO_LARGE",
                        Severity.MEDIUM,
                        "%s is too large to inspect (%d bytes)" % (info.filename, info.file_size),
                    )
                    continue
                scan = scan_bytes(zf.read(info.filename))
                if scan.dangerous:
                    r.meta.setdefault("pickle_globals", []).extend(scan.dangerous[:10])
                    r.add(
                        "PICKLE_RCE",
                        Severity.HIGH,
                        "%s calls %s when loaded"
                        % (info.filename, ", ".join(scan.dangerous[:4])),
                    )
                if scan.unknown:
                    r.meta.setdefault("unknown_globals", []).extend(scan.unknown[:10])
                    r.add(
                        "PICKLE_UNKNOWN_GLOBAL",
                        Severity.MEDIUM,
                        "%s calls non-allowlisted global(s): %s"
                        % (info.filename, ", ".join(scan.unknown[:4])),
                    )
                if scan.error:
                    r.add("PICKLE_UNREADABLE", Severity.MEDIUM, "%s: %s" % (info.filename, scan.error))
                if scan.truncated:
                    r.add(
                        "PICKLE_TRUNCATED",
                        Severity.MEDIUM,
                        "%s exceeds the inspection limit; the scan may be incomplete"
                        % info.filename,
                    )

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
