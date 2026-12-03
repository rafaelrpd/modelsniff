"""Locate real PE (Windows) executables inside a byte region.

A bare ``MZ`` prefix is not evidence: quantized tensor data contains it by
chance every few dozen kilobytes. A real PE header has ``e_lfanew`` at 0x3C
pointing at the ``PE\\0\\0`` signature, which is what we validate.
"""

from __future__ import annotations

import os
import struct
from pathlib import Path
from typing import List, Optional

__all__ = ["find_pe", "find_elf"]

_CHUNK = 8 * 1024 * 1024


def find_pe(path: Path, start: int = 0, size: Optional[int] = None, limit: int = 5) -> List[int]:
    """Return absolute offsets of valid PE headers in ``[start, size)``."""
    if size is None:
        size = os.path.getsize(path)
    size = min(size, os.path.getsize(path))
    hits: List[int] = []
    if start >= size:
        return hits
    with open(path, "rb") as f:
        pos = start
        carry = b""
        while pos < size:
            f.seek(pos)
            buf = f.read(min(_CHUNK, size - pos))
            if not buf:
                break
            blob = carry + buf
            base = pos - len(carry)
            i = 0
            while True:
                i = blob.find(b"MZ", i)
                if i < 0:
                    break
                if i + 0x40 <= len(blob):
                    lfanew = struct.unpack("<I", blob[i + 0x3C : i + 0x40])[0]
                    if 0x40 <= lfanew < 0x1000:
                        with open(path, "rb") as g:
                            g.seek(base + i + lfanew)
                            if g.read(4) == b"PE\x00\x00":
                                hits.append(base + i)
                                if len(hits) >= limit:
                                    return hits
                i += 2
            carry = blob[-0x400:]
            pos += len(buf)
    return hits


def find_elf(path: Path, start: int = 0, size: Optional[int] = None, limit: int = 5) -> List[int]:
    """Return absolute offsets of ELF headers in ``[start, size)``."""
    if size is None:
        size = os.path.getsize(path)
    size = min(size, os.path.getsize(path))
    hits: List[int] = []
    if start >= size:
        return hits
    with open(path, "rb") as f:
        pos = start
        carry = b""
        while pos < size:
            f.seek(pos)
            buf = f.read(min(_CHUNK, size - pos))
            if not buf:
                break
            blob = carry + buf
            base = pos - len(carry)
            i = 0
            while True:
                i = blob.find(b"\x7fELF", i)
                if i < 0:
                    break
                # EI_CLASS and EI_DATA must be sane for a real ELF header.
                if i + 6 <= len(blob) and blob[i + 4] in (1, 2) and blob[i + 5] in (1, 2):
                    hits.append(base + i)
                    if len(hits) >= limit:
                        return hits
                i += 4
            carry = blob[-8:]
            pos += len(buf)
    return hits
