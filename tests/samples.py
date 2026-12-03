"""Builders for synthetic model files used by the tests.

These are inert bytes: nothing here is ever executed, imported or handed to a
real loader. The point is to reproduce the *shape* of known attacks so the
detectors can be tested.
"""

from __future__ import annotations

import json
import pickle
import struct
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


def pe_stub() -> bytes:
    """A structurally valid (but harmless) PE header."""
    blob = bytearray(b"MZ" + b"\x00" * 0x3A)
    blob[0x3C:0x40] = struct.pack("<I", 0x80)
    blob += b"\x00" * (0x80 - len(blob))
    blob += b"PE\x00\x00" + b"\x00" * 64
    return bytes(blob)


def make_safetensors(
    path: Path,
    count: int = 4,
    extra: bytes = b"",
    metadata: Optional[Dict[str, str]] = None,
) -> Path:
    header: Dict[str, object] = {}
    if metadata:
        header["__metadata__"] = metadata
    nbytes = count * 4
    header["w"] = {"dtype": "F32", "shape": [count], "data_offsets": [0, nbytes]}
    raw = json.dumps(header).encode()
    payload = struct.pack("<%df" % count, *([1.0] * count))
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + payload + extra)
    return path


def _gguf_str(value: str) -> bytes:
    raw = value.encode()
    return struct.pack("<Q", len(raw)) + raw


def make_gguf(
    path: Path,
    metadata: Optional[Dict[str, object]] = None,
    tensors: Sequence[Tuple[str, List[int], int]] = (),
    data: bytes = b"",
    trailing: bytes = b"",
) -> Path:
    metadata = metadata or {}
    kv = b""
    for key, value in metadata.items():
        kv += _gguf_str(key)
        if isinstance(value, bool):
            kv += struct.pack("<I", 7) + bytes([int(value)])
        elif isinstance(value, str):
            kv += struct.pack("<I", 8) + _gguf_str(value)
        elif isinstance(value, int):
            kv += struct.pack("<I", 4) + struct.pack("<I", value)
        else:
            raise TypeError("unsupported metadata value: %r" % (value,))

    body = b"GGUF" + struct.pack("<I", 3)
    body += struct.pack("<Q", len(tensors)) + struct.pack("<Q", len(metadata)) + kv
    offset = 0
    for name, dims, ttype in tensors:
        body += _gguf_str(name)
        body += struct.pack("<I", len(dims))
        body += b"".join(struct.pack("<Q", d) for d in dims)
        body += struct.pack("<I", ttype)
        body += struct.pack("<Q", offset)
        count = 1
        for d in dims:
            count *= d
        offset += count * 4  # tests only use F32 tensors
    body += b"\x00" * ((-len(body)) % 32)
    path.write_bytes(body + data + trailing)
    return path


class _Rce:
    def __init__(self, command: str = "calc.exe") -> None:
        self.command = command

    def __reduce__(self):
        import os

        return (os.system, (self.command,))


def pickle_rce(path: Path, protocol: int = 2) -> Path:
    path.write_bytes(pickle.dumps(_Rce(), protocol=protocol))
    return path


def pickle_clean(path: Path) -> Path:
    path.write_bytes(pickle.dumps({"weights": [1.0, 2.0]}, protocol=4))
    return path


def make_torch_zip(path: Path, pickle_bytes: bytes, extra_trailing: bytes = b"") -> Path:
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("archive/data.pkl", pickle_bytes)
        zf.writestr("archive/version", "3\n")
    if extra_trailing:
        with open(path, "ab") as f:
            f.write(extra_trailing)
    return path


def make_zip(path: Path, entries: Dict[str, bytes], extra_trailing: bytes = b"") -> Path:
    with zipfile.ZipFile(path, "w") as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    if extra_trailing:
        with open(path, "ab") as f:
            f.write(extra_trailing)
    return path


def _patch_single_entry(path: Path, local_offset: int, value: bytes, central_offset: int) -> Path:
    data = bytearray(path.read_bytes())
    data[local_offset : local_offset + len(value)] = value
    index = data.rfind(b"PK\x01\x02")
    if index >= 0:
        data[index + central_offset : index + central_offset + len(value)] = value
    path.write_bytes(bytes(data))
    return path


def set_first_entry_flags(path: Path, bit: int = 0x40) -> Path:
    """Set a general-purpose flag (0x40 = strong encryption) on a single-entry zip."""
    data = bytearray(path.read_bytes())
    data[6] |= bit
    index = data.rfind(b"PK\x01\x02")
    if index >= 0:
        data[index + 8] |= bit
    path.write_bytes(bytes(data))
    return path


def set_first_entry_compression(path: Path, method: int = 99) -> Path:
    """Rewrite the compression method of a single-entry zip to an unsupported one."""
    return _patch_single_entry(path, 8, struct.pack("<H", method), 10)

