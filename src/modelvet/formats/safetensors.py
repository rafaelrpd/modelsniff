"""safetensors: 8-byte little-endian header length, JSON header, raw tensors."""

from __future__ import annotations

import json
import struct
from pathlib import Path

from ..core import ModelParseError, Result, Severity
from ..pe import find_elf, find_pe

__all__ = ["analyze", "MAX_HEADER"]

MAX_HEADER = 512 * 1024 * 1024


def analyze(path: Path, size: int) -> Result:
    r = Result(path, size, "safetensors")
    if size < 10:
        raise ModelParseError("file too small to be safetensors")

    with open(path, "rb") as f:
        raw_n = f.read(8)
        if len(raw_n) < 8:
            raise ModelParseError("truncated header length")
        n = struct.unpack("<Q", raw_n)[0]
        if n < 2 or n > MAX_HEADER:
            raise ModelParseError("implausible header length (%d)" % n)
        if 8 + n > size:
            raise ModelParseError("header length exceeds file size")
        raw = f.read(n)

    try:
        header = json.loads(raw)
    except Exception as exc:  # noqa: BLE001 - surfaced as a finding
        raise ModelParseError("invalid header JSON: %s" % exc) from exc
    if not isinstance(header, dict):
        raise ModelParseError("header is not a JSON object")

    metadata = header.pop("__metadata__", None)
    if isinstance(metadata, dict) and metadata:
        r.meta["metadata"] = {str(k): str(v)[:120] for k, v in metadata.items()}
        from .pickle_scan import suspicious_text

        hits = suspicious_text(json.dumps(metadata))
        if hits:
            r.add(
                "SUSPICIOUS_METADATA",
                Severity.MEDIUM,
                "metadata contains suspicious terms: %s" % ", ".join(sorted(hits)),
            )

    data_len = size - 8 - n
    end = 0
    malformed = []
    overflow = []
    for name, tensor in header.items():
        if not isinstance(tensor, dict):
            malformed.append(name)
            continue
        offs = tensor.get("data_offsets")
        if (
            not isinstance(offs, list)
            or len(offs) != 2
            or not all(isinstance(x, int) and x >= 0 for x in offs)
            or offs[0] > offs[1]
        ):
            malformed.append(name)
            continue
        if offs[1] > data_len:
            overflow.append(name)
            continue
        end = max(end, offs[1])

    if malformed:
        r.add(
            "TENSOR_OFFSET_OOB",
            Severity.HIGH,
            "%d tensor(s) have invalid offsets (e.g. %r)" % (len(malformed), malformed[0]),
        )
        return r
    if overflow:
        r.add(
            "TRUNCATED",
            Severity.HIGH,
            "%d tensor(s) point past end of file (e.g. %r)" % (len(overflow), overflow[0]),
        )
        return r

    r.meta["tensors"] = len(header)
    r.meta["data_bytes"] = data_len
    r.meta["trailing_bytes"] = data_len - end

    if data_len > end:
        trailing = data_len - end
        sev = Severity.HIGH if trailing > 64 * 1024 else Severity.MEDIUM
        r.add(
            "TRAILING_DATA",
            sev,
            "%s of data after the last tensor" % _human(trailing),
        )
    elif data_len < end:
        r.add("TRUNCATED", Severity.HIGH, "%s missing" % _human(end - data_len))

    for finder, label, code in ((find_pe, "PE", "EMBEDDED_PE"), (find_elf, "ELF", "EMBEDDED_ELF")):
        offsets = finder(path, 8 + n + end, size)
        if offsets:
            r.add(
                code,
                Severity.HIGH,
                "embedded %s executable at offset %d" % (label, offsets[0]),
            )

    return r


def _human(n: int) -> str:
    for unit, step in (("GiB", 1 << 30), ("MiB", 1 << 20), ("KiB", 1 << 10)):
        if n >= step:
            return "%.1f %s" % (n / step, unit)
    return "%d bytes" % n
