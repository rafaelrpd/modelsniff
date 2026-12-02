"""Legacy whisper.cpp ``ggml`` files (``.bin``), magic ``ggml``.

Layout: magic, 11 int32 hyper-parameters, mel filterbank, vocabulary, then
interleaved tensor descriptors and data. The format has no length field, so the
only way to prove nothing was appended is to walk every tensor and check that
the last one ends exactly at EOF.
"""

from __future__ import annotations

import struct
from pathlib import Path

from ..core import ModelParseError, Result, Severity
from ..pe import find_elf, find_pe
from .gguf import GGML_TYPE_SIZES

__all__ = ["analyze", "MAGICS"]

MAGICS = (b"lmgg", b"fmgg", b"nmgg", b"gmgg")


def analyze(path: Path, size: int) -> Result:
    r = Result(path, size, "ggml-legacy")
    with open(path, "rb") as f:
        f.seek(4)
        raw = f.read(44)
        if len(raw) < 44:
            raise ModelParseError("file too small for ggml header")
        hp = struct.unpack("<11i", raw)

        if not (0 < hp[0] < 2_000_000 and 0 < hp[2] < 100_000):
            # Not whisper: another ggml variant without a verifiable size table.
            r.format = "ggml-legacy (unknown variant)"
            r.add(
                "GGML_VARIANT",
                Severity.LOW,
                "unrecognised ggml variant; structure not verified",
            )
            for finder, label, code in (
                (find_pe, "PE", "EMBEDDED_PE"),
                (find_elf, "ELF", "EMBEDDED_ELF"),
            ):
                hits = finder(path, 0, size)
                if hits:
                    r.add(
                        code,
                        Severity.HIGH,
                        "embedded %s executable at offset %d" % (label, hits[0]),
                    )
            return r

        r.meta.update({"vocab_size": hp[0], "state": hp[2], "layers": hp[5]})

        mel = f.read(8)
        if len(mel) < 8:
            raise ModelParseError("truncated mel header")
        n_mels, n_bins = struct.unpack("<ii", mel)
        if not (0 < n_mels < 4096 and 0 < n_bins < 8192):
            raise ModelParseError("implausible mel filters")
        f.seek(f.tell() + n_mels * n_bins * 4)

        raw_vocab = f.read(4)
        if len(raw_vocab) < 4:
            raise ModelParseError("truncated vocabulary count")
        n_vocab = struct.unpack("<i", raw_vocab)[0]
        if not (0 < n_vocab < 2_000_000):
            raise ModelParseError("implausible vocabulary size")

        for _ in range(n_vocab):
            entry = f.read(4)
            if len(entry) < 4:
                raise ModelParseError("truncated vocabulary")
            length = struct.unpack("<i", entry)[0]
            if not (0 <= length < 4096):
                raise ModelParseError("corrupt vocabulary entry")
            f.read(length)

        pos = f.tell()
        tensors = 0
        while pos < size:
            f.seek(pos)
            head = f.read(8)
            if len(head) < 8:
                raise ModelParseError("truncated tensor descriptor")
            ndims, name_len = struct.unpack("<ii", head)
            if not (1 <= ndims <= 4 and 1 <= name_len <= 200):
                r.add(
                    "STRUCTURE_BROKEN",
                    Severity.HIGH,
                    "tensor table breaks at offset %#x" % pos,
                )
                break
            pos += 8
            ttype = struct.unpack("<i", f.read(4))[0]
            pos += 4
            dims = struct.unpack("<%di" % ndims, f.read(4 * ndims))
            pos += 4 * ndims
            name = f.read(name_len)
            pos += name_len
            spec = GGML_TYPE_SIZES.get(ttype)
            if spec is None:
                r.add(
                    "UNKNOWN_TENSOR_TYPE",
                    Severity.HIGH,
                    "unknown tensor type %d for %r" % (ttype, name[:40]),
                )
                break
            count = 1
            for d in dims:
                count *= d
            block, block_bytes = spec
            pos += (count // block) * block_bytes
            tensors += 1
            if pos > size:
                r.add("TRUNCATED", Severity.HIGH, "last tensor runs past end of file")
                break

    r.meta.update({"tensors": tensors, "tensor_end": pos, "trailing_bytes": size - pos})
    if pos == size and tensors:
        r.meta["verified"] = True
    elif size - pos > 0:
        r.add("TRAILING_DATA", Severity.HIGH, "%d bytes after the last tensor" % (size - pos))

    for finder, label, code in ((find_pe, "PE", "EMBEDDED_PE"), (find_elf, "ELF", "EMBEDDED_ELF")):
        hits = finder(path, pos, size)
        if hits:
            r.add(code, Severity.HIGH, "embedded %s executable at offset %d" % (label, hits[0]))

    return r
