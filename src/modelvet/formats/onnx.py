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
    with open(path, "rb") as f:
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as buf:
            while pos < size:
                key, pos = _varint(buf, pos, size)
                if key is None or key == 0:
                    break
                field, wire = key >> 3, key & 7
                if first_field is None:
                    first_field = field
                if field == 0:
                    break
                if wire == 0:
                    _, pos = _varint(buf, pos, size)
                elif wire == _WIRE_FIXED64:
                    pos += 8
                elif wire == _WIRE_LEN:
                    length, pos = _varint(buf, pos, size)
                    if length is None:
                        break
                    pos += length
                elif wire == _WIRE_FIXED32:
                    pos += 4
                else:
                    break
                if pos > size:
                    break
                fields += 1

    r.meta["protobuf_fields"] = fields
    if fields == 0:
        r.add("INVALID_PROTOBUF", Severity.HIGH, "not a readable protobuf message")
        return r
    if first_field != 1:
        r.add("UNEXPECTED_LAYOUT", Severity.LOW, "first protobuf field is not ir_version")

    if pos != size:
        trailing = size - pos
        sev = Severity.MEDIUM if trailing > 1024 else Severity.LOW
        r.add(
            "TRAILING_DATA",
            sev,
            "%d bytes after the protobuf message ends" % trailing,
        )
        start = pos
    else:
        start = size

    for finder, label, code in ((find_pe, "PE", "EMBEDDED_PE"), (find_elf, "ELF", "EMBEDDED_ELF")):
        hits = finder(path, start, size)
        if hits:
            r.add(code, Severity.HIGH, "embedded %s executable at offset %d" % (label, hits[0]))

    return r
