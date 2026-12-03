"""ONNX is a protobuf message. Walking its top-level fields tells us whether the
file ends where the message ends, so appended bytes are detectable without a
schema.
"""

from __future__ import annotations

import mmap
from pathlib import Path

from ..core import ModelParseError, Result, Severity
from ..pe import find_elf, find_pe

__all__ = ["analyze"]

_WIRE_FIXED64 = 1
_WIRE_LEN = 2
_WIRE_FIXED32 = 5

# A PE/ELF header consumed by a bogus field parse can start slightly before the
# point where the walk gives up, so look back a little.
_BACKSTOP = 4096


def _varint(buf, pos: int, end: int):
    value = 0
    shift = 0
    while True:
        if pos >= end:
            return None, pos
        byte = buf[pos]
        pos += 1
        value |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return value, pos
        shift += 7
        if shift > 63:
            return None, pos


def analyze(path: Path, size: int) -> Result:
    r = Result(path, size, "onnx")
    if size == 0:
        raise ModelParseError("empty file")

    fields = 0
    first_field = None
    pos = 0
    last_good = 0

    with open(path, "rb") as f:
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as buf:
            while pos < size:
                field_start = pos
                key, pos = _varint(buf, pos, size)
                if key is None or key == 0:
                    pos = field_start
                    break
                field, wire = key >> 3, key & 7
                if field == 0:
                    pos = field_start
                    break

                if wire == 0:
                    value, pos = _varint(buf, pos, size)
                    if value is None:
                        pos = field_start
                        break
                elif wire == _WIRE_FIXED64:
                    if pos + 8 > size:
                        pos = field_start
                        break
                    pos += 8
                elif wire == _WIRE_LEN:
                    length, pos = _varint(buf, pos, size)
                    if length is None or pos + length > size:
                        pos = field_start
                        break
                    pos += length
                elif wire == _WIRE_FIXED32:
                    if pos + 4 > size:
                        pos = field_start
                        break
                    pos += 4
                else:  # groups (3/4) are not valid at the top level
                    pos = field_start
                    break

                if first_field is None:
                    first_field = field
                last_good = pos
                fields += 1

    r.meta["protobuf_fields"] = fields

    if fields == 0:
        r.add("INVALID_FORMAT", Severity.HIGH, "not a readable protobuf message")
        return r
    if first_field != 1:
        r.add("UNEXPECTED_LAYOUT", Severity.LOW, "first protobuf field is not ir_version")

    trailing = size - last_good
    if trailing > 0:
        r.add(
            "TRAILING_DATA",
            Severity.MEDIUM,
            "%d bytes after the protobuf message ends" % trailing,
        )
        scan_from = max(0, last_good - _BACKSTOP)
    else:
        scan_from = size

    for finder, label, code in ((find_pe, "PE", "EMBEDDED_PE"), (find_elf, "ELF", "EMBEDDED_ELF")):
        hits = finder(path, scan_from, size)
        if hits:
            r.add(code, Severity.HIGH, "embedded %s executable at offset %d" % (label, hits[0]))
            break

    return r
