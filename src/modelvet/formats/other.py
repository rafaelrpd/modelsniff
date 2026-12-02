"""Formats we can identify but not deeply verify, plus unknown binaries.

For anything that is not a recognised model format we still scan the tail for a
real PE/ELF header, which catches lazy polyglots without paying for a full scan
of every random ``.bin`` on the machine.
"""

from __future__ import annotations

import struct
from pathlib import Path

from ..core import Result, Severity
from ..pe import find_elf, find_pe

__all__ = ["analyze", "by_magic"]

_TAIL = 8 * 1024 * 1024

MAGIC_FORMATS = {
    b"\x89HDF\r\n\x1a\n": "hdf5",
    b"TFL3": "tflite",
    b"\x93NUMPY": "numpy",
    b"SQLite format 3\x00": "sqlite",
    b"BPLIST": "coreml-plist",
}


def by_magic(head: bytes):
    for magic, name in MAGIC_FORMATS.items():
        if head.startswith(magic):
            return name
    return None


def analyze(path: Path, size: int, name: str = "unknown") -> Result:
    r = Result(path, size, name)
    if name in ("hdf5", "tflite", "numpy", "coreml-plist", "sqlite"):
        r.add(
            "NOT_VERIFIED",
            Severity.LOW,
            "format recognised but end-of-file is not verified",
        )
    start = max(0, size - _TAIL)
    for finder, label, code in ((find_pe, "PE", "EMBEDDED_PE"), (find_elf, "ELF", "EMBEDDED_ELF")):
        hits = finder(path, start, size)
        if hits:
            r.add(code, Severity.HIGH, "embedded %s executable at offset %d" % (label, hits[0]))
            break
    return r


def is_zip_entry_like(head: bytes) -> bool:
    return head[:4] == b"PK\x03\x04"


def zip_eocd_offset(path: Path, size: int) -> int:
    """Offset of the end-of-central-directory signature, or -1."""
    with open(path, "rb") as f:
        f.seek(max(0, size - 66_000))
        tail = f.read()
    pos = tail.rfind(b"PK\x05\x06")
    return -1 if pos < 0 else max(0, size - 66_000) + pos


def read_u32(data: bytes, offset: int) -> int:
    return struct.unpack("<I", data[offset : offset + 4])[0]
