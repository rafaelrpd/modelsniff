"""Streaming search for embedded executables and scripts.

Signatures are searched with ``bytes.find`` over 4 MiB chunks with a 4 KiB
overlap, so a header that straddles a chunk boundary is still seen. Anything
that needs bytes outside the current chunk is fetched with a small targeted
read; the file is never loaded into memory as a whole.

Each signature is validated before it is reported:

* PE      - ``MZ`` plus ``e_lfanew`` in range pointing at ``PE\\0\\0``, or the
            DOS stub text, which survives a broken ``e_lfanew``.
* ELF     - ``\\x7fELF`` with plausible class, data encoding and version.
* Mach-O  - thin magic with a sane cputype/filetype/cmd table, and fat magic
            only when the architecture table looks real (a Java class file also
            starts with ``0xCAFEBABE``).
* script  - a shebang at the start of a line naming a known interpreter,
            followed by a short printable line.
"""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Dict, List, Optional, Tuple

__all__ = [
    "ExecHit",
    "scan_executables",
    "CHUNK_SIZE",
    "OVERLAP",
    "SEVERITY_HIGH",
    "SEVERITY_MEDIUM",
]

CHUNK_SIZE = 4 * 1024 * 1024
OVERLAP = 4096

SEVERITY_HIGH = "high"
SEVERITY_MEDIUM = "medium"

_MACHO_THIN = {
    b"\xfe\xed\xfa\xce": (True, False),
    b"\xfe\xed\xfa\xcf": (True, True),
    b"\xce\xfa\xed\xfe": (False, False),
    b"\xcf\xfa\xed\xfe": (False, True),
}
_MACHO_FAT = b"\xca\xfe\xba\xbe"
_DOS_STUB = b"This program cannot be run in DOS mode"
_ELF_MAGIC = b"\x7fELF"
_SHEBANG = b"#!"

_MAX_SHEBANG = 256

_INTERPRETERS = {
    "sh", "bash", "zsh", "python", "python2", "python3", "env",
    "perl", "ruby", "node", "pwsh",
}


@dataclass(frozen=True)
class ExecHit:
    code: str
    offset: int
    severity: str
    detail: str


def _read_at(handle: BinaryIO, offset: int, length: int, end: int) -> bytes:
    if offset < 0 or offset >= end:
        return b""
    handle.seek(offset)
    return handle.read(min(length, end - offset))


def _slice(
    handle: BinaryIO,
    blob: bytes,
    index: int,
    length: int,
    end: int,
    base: int,
) -> bytes:
    """``length`` bytes at ``index`` in ``blob``, reading past the chunk if needed."""
    if index + length <= len(blob):
        return blob[index : index + length]
    absolute = base + index
    tail = blob[index:]
    rest = _read_at(handle, absolute + len(tail), length - len(tail), end)
    return tail + rest


def scan_executables(
    path: Path,
    start: int = 0,
    end: Optional[int] = None,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = OVERLAP,
) -> List[ExecHit]:
    """Search ``[start, end)`` of ``path`` for embedded executables/scripts."""
    size = os.path.getsize(path)
    limit = size if end is None else min(end, size)
    begin = max(0, start)
    if begin >= limit:
        return []

    hits: List[ExecHit] = []
    with open(path, "rb") as handle:
        position = begin
        carry = b""
        while position < limit:
            handle.seek(position)
            buffer = handle.read(min(chunk_size, limit - position))
            if not buffer:
                break
            blob = carry + buffer
            base = position - len(carry)
            hits.extend(_scan_blob(handle, blob, base, limit))
            carry = blob[-overlap:] if overlap else b""
            position += len(buffer)

    unique: Dict[Tuple[str, int], ExecHit] = {}
    for hit in hits:
        unique.setdefault((hit.code, hit.offset), hit)
    return sorted(unique.values(), key=lambda item: (item.offset, item.code))


def _scan_blob(handle: BinaryIO, blob: bytes, base: int, end: int) -> List[ExecHit]:
    hits: List[ExecHit] = []
    hits.extend(_scan_pe(handle, blob, base, end))
    hits.extend(_scan_elf(handle, blob, base, end))
    hits.extend(_scan_macho(handle, blob, base, end))
    hits.extend(_scan_script(handle, blob, base, end))
    return hits


# ---------------------------------------------------------------- PE


def _scan_pe(handle: BinaryIO, blob: bytes, base: int, end: int) -> List[ExecHit]:
    hits: List[ExecHit] = []
    index = 0
    while True:
        index = blob.find(b"MZ", index)
        if index < 0:
            break
        absolute = base + index
        header = _slice(handle, blob, index, 0x40, end, base)
        if len(header) >= 0x40:
            lfanew = struct.unpack("<I", header[0x3C:0x40])[0]
            if 0x40 <= lfanew < 0x1000:
                signature = _read_at(handle, absolute + lfanew, 4, end)
                if signature == b"PE\x00\x00":
                    hits.append(
                        ExecHit("EMBEDDED_PE", absolute, SEVERITY_HIGH, "MZ + PE header")
                    )
                    index += 2
                    continue
        stub = _slice(handle, blob, index, 256, end, base)
        if _DOS_STUB in stub:
            hits.append(
                ExecHit("EMBEDDED_PE", absolute, SEVERITY_HIGH, "MZ + DOS stub text")
            )
        index += 2
    return hits


# ---------------------------------------------------------------- ELF


def _scan_elf(handle: BinaryIO, blob: bytes, base: int, end: int) -> List[ExecHit]:
    hits: List[ExecHit] = []
    index = 0
    while True:
        index = blob.find(_ELF_MAGIC, index)
        if index < 0:
            break
        absolute = base + index
        header = _slice(handle, blob, index, 7, end, base)
        if (
            len(header) >= 7
            and header[4] in (1, 2)
            and header[5] in (1, 2)
            and header[6] == 1
        ):
            hits.append(ExecHit("EMBEDDED_ELF", absolute, SEVERITY_HIGH, "ELF header"))
        index += 4
    return hits


# ---------------------------------------------------------------- Mach-O


def _scan_macho(handle: BinaryIO, blob: bytes, base: int, end: int) -> List[ExecHit]:
    hits: List[ExecHit] = []
    for magic, (big_endian, is_64) in _MACHO_THIN.items():
        index = 0
        while True:
            index = blob.find(magic, index)
            if index < 0:
                break
            absolute = base + index
            if _macho_thin_ok(handle, blob, index, end, base, big_endian, is_64):
                hits.append(
                    ExecHit("EMBEDDED_MACHO", absolute, SEVERITY_HIGH, "Mach-O header")
                )
            index += 4

    index = 0
    while True:
        index = blob.find(_MACHO_FAT, index)
        if index < 0:
            break
        absolute = base + index
        if _macho_fat_ok(handle, blob, index, end, base):
            hits.append(
                ExecHit("EMBEDDED_MACHO", absolute, SEVERITY_HIGH, "Mach-O fat header")
            )
        index += 4
    return hits


def _macho_thin_ok(
    handle: BinaryIO,
    blob: bytes,
    index: int,
    end: int,
    base: int,
    big_endian: bool,
    is_64: bool,
) -> bool:
    need = 32 if is_64 else 28
    header = _slice(handle, blob, index, need, end, base)
    if len(header) < need:
        return False
    fmt = ">" if big_endian else "<"
    cputype, _subtype, filetype, ncmds, sizeofcmds = struct.unpack(
        fmt + "iiIII", header[4:24]
    )
    if (cputype & 0x00FFFFFF) not in (7, 12, 18):
        return False
    if not 1 <= filetype <= 12:
        return False
    if not 0 <= ncmds < 10000:
        return False
    return 0 <= sizeofcmds < 128 * 1024 * 1024


def _macho_fat_ok(
    handle: BinaryIO, blob: bytes, index: int, end: int, base: int
) -> bool:
    header = _slice(handle, blob, index, 8, end, base)
    if len(header) < 8:
        return False
    count = struct.unpack(">I", header[4:8])[0]
    # A Java class file stores minor/major here (major >= 45), so it fails this.
    if not 1 <= count <= 20:
        return False
    arch = _slice(handle, blob, index + 8, 20, end, base)
    if len(arch) < 20:
        return False
    cputype, _subtype, offset, size, _align = struct.unpack(">iiIII", arch)
    if (cputype & 0x00FFFFFF) not in (7, 12, 18):
        return False
    if size == 0 or offset < 8 + count * 20:
        return False
    return offset + size <= end


# ---------------------------------------------------------------- scripts


def _scan_script(handle: BinaryIO, blob: bytes, base: int, end: int) -> List[ExecHit]:
    hits: List[ExecHit] = []
    index = 0
    while True:
        index = blob.find(_SHEBANG, index)
        if index < 0:
            break
        absolute = base + index
        if absolute == 0 or _read_at(handle, absolute - 1, 1, end) == b"\n":
            line = _read_at(handle, absolute, _MAX_SHEBANG + 1, end).split(b"\n", 1)[0]
            if _script_line_ok(line):
                hits.append(
                    ExecHit("EMBEDDED_SCRIPT", absolute, SEVERITY_MEDIUM, "shebang line")
                )
        index += 2
    return hits


def _script_line_ok(line: bytes) -> bool:
    if not line.startswith(_SHEBANG) or len(line) >= _MAX_SHEBANG:
        return False
    if any(byte < 0x20 and byte != 0x09 for byte in line) or 0x7F in line:
        return False
    try:
        text = line.decode("ascii")
    except UnicodeDecodeError:
        return False

    parts = text[2:].strip().split()
    if not parts:
        return False
    program = parts[0].rsplit("/", 1)[-1]
    if program == "env":
        remainder = [part for part in parts[1:] if not part.startswith("-")]
        if not remainder:
            return True
        program = remainder[0].rsplit("/", 1)[-1]
    return program in _INTERPRETERS or program.startswith("python")
