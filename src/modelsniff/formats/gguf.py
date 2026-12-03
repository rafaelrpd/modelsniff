"""GGUF: the format llama.cpp / Ollama load.

The loader trusts the header and ignores everything after the last tensor, so
appending bytes is invisible to it. We compute where the tensors actually end
and compare with the file size, then look for a real PE/ELF there.

We also read ``tokenizer.chat_template``: it ships with the model and is fed to
the chat loop, so hidden instructions in it are a prompt-injection vector.
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any, Dict, List, Tuple

from ..core import ModelParseError, Result, Severity
from ..pe import find_elf, find_pe
from .pickle_scan import suspicious_text

__all__ = ["analyze", "GGML_TYPE_SIZES", "GGUF_VALUE_TYPES"]

# ggml tensor type -> (elements per block, bytes per block)
GGML_TYPE_SIZES: Dict[int, Tuple[int, int]] = {
    0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24),
    8: (32, 34), 9: (32, 36), 10: (256, 84), 11: (256, 110), 12: (256, 144),
    13: (256, 176), 14: (256, 210), 15: (256, 292), 16: (256, 66), 17: (256, 74),
    18: (256, 98), 19: (256, 50), 20: (32, 18), 21: (256, 110), 22: (256, 82),
    23: (256, 136), 24: (1, 1), 25: (1, 2), 26: (1, 4), 27: (1, 8), 28: (1, 8),
    29: (256, 56), 30: (1, 2), 34: (256, 54), 35: (256, 66), 39: (32, 17),
}

GGUF_VALUE_TYPES = {
    0: "u8", 1: "i8", 2: "u16", 3: "i16", 4: "u32", 5: "i32", 6: "f32",
    7: "bool", 8: "str", 9: "arr", 10: "u64", 11: "i64", 12: "f64",
}

_STRUCT = {
    "u8": "<B", "i8": "<b", "u16": "<H", "i16": "<h", "u32": "<I", "i32": "<i",
    "f32": "<f", "f64": "<d", "u64": "<Q", "i64": "<q",
}

_MAX_STR = 1 << 28
_MAX_ARRAY = 5_000_000
_MAX_TENSORS = 100_000


def _read(f, fmt: str):
    raw = f.read(struct.calcsize(fmt))
    if len(raw) < struct.calcsize(fmt):
        raise ModelParseError("unexpected end of file")
    return struct.unpack(fmt, raw)[0]


def _read_str(f) -> str:
    n = _read(f, "<Q")
    if n > _MAX_STR:
        raise ModelParseError("implausible string length (%d)" % n)
    raw = f.read(n)
    if len(raw) < n:
        raise ModelParseError("truncated string")
    return raw.decode("utf-8", "replace")


def _read_value(f, vtype: int) -> Any:
    name = GGUF_VALUE_TYPES.get(vtype)
    if name is None:
        raise ModelParseError("unknown metadata value type %d" % vtype)
    if name == "str":
        return _read_str(f)
    if name == "bool":
        raw = f.read(1)
        if not raw:
            raise ModelParseError("truncated bool")
        return raw[0] != 0
    if name == "arr":
        atype = _read(f, "<I")
        count = _read(f, "<Q")
        if count > _MAX_ARRAY:
            raise ModelParseError("implausible array length (%d)" % count)
        aname = GGUF_VALUE_TYPES.get(atype)
        if aname is None:
            raise ModelParseError("unknown array element type %d" % atype)
        if aname == "str":
            return [_read_str(f) for _ in range(count)]
        if aname == "bool":
            raw = f.read(count)
            return list(raw)
        if aname == "arr":
            raise ModelParseError("nested arrays are not supported")
        fmt = _STRUCT[aname]
        size = struct.calcsize(fmt)
        raw = f.read(size * count)
        if len(raw) < size * count:
            raise ModelParseError("truncated array")
        if count == 0:
            return []
        return list(struct.unpack("<" + fmt[1:] * count, raw))
    return _read(f, _STRUCT[name])


def analyze(path: Path, size: int) -> Result:
    r = Result(path, size, "GGUF")
    with open(path, "rb") as f:
        f.seek(4)
        version = _read(f, "<I")
        if version < 2:
            r.add("GGUF_V1", Severity.LOW, "version 1 layouts are not fully verified")
        n_tensors = _read(f, "<Q")
        n_kv = _read(f, "<Q")
        if n_tensors > _MAX_TENSORS:
            raise ModelParseError("implausible tensor count (%d)" % n_tensors)

        kv: Dict[str, Any] = {}
        for _ in range(n_kv):
            key = _read_str(f)
            kv[key] = _read_value(f, _read(f, "<I"))

        tensors: List[Tuple[str, List[int], int, int]] = []
        for _ in range(n_tensors):
            name = _read_str(f)
            ndims = _read(f, "<I")
            if ndims > 8:
                raise ModelParseError("implausible tensor rank (%d)" % ndims)
            dims = [_read(f, "<Q") for _ in range(ndims)]
            ttype = _read(f, "<I")
            offset = _read(f, "<Q")
            tensors.append((name, dims, ttype, offset))

        align = kv.get("general.alignment", 32)
        if not isinstance(align, int) or align <= 0 or align > 1 << 20:
            align = 32
        here = f.tell()
        data_start = (here + align - 1) // align * align

    r.meta.update(
        {
            "version": version,
            "tensors": len(tensors),
            "kv_count": len(kv),
            "alignment": align,
            "data_start": data_start,
        }
    )
    arch = kv.get("general.architecture")
    if isinstance(arch, str):
        r.meta["architecture"] = arch
    for key in ("general.name", "general.basename", "general.license"):
        if isinstance(kv.get(key), str):
            r.meta[key] = kv[key][:120]

    end_max = 0
    unknown_types = 0
    for _name, dims, ttype, offset in tensors:
        count = 1
        for d in dims:
            count *= d
        spec = GGML_TYPE_SIZES.get(ttype)
        if spec is None:
            unknown_types += 1
            continue
        block, block_bytes = spec
        nbytes = (count // block) * block_bytes
        end_max = max(end_max, data_start + offset + nbytes)

    r.meta["tensor_end"] = end_max
    if unknown_types:
        r.add(
            "UNKNOWN_TENSOR_TYPE",
            Severity.LOW,
            "%d tensor(s) use an unknown ggml type; end-of-data not verified" % unknown_types,
        )

    if end_max:
        trailing = size - end_max
        r.meta["trailing_bytes"] = trailing
        if trailing > 64 * 1024:
            r.add("TRAILING_DATA", Severity.HIGH, "%s after the last tensor" % _human(trailing))
        elif trailing > align:
            r.add("TRAILING_DATA", Severity.MEDIUM, "%s after the last tensor" % _human(trailing))

    template = kv.get("tokenizer.chat_template")
    templates = template if isinstance(template, list) else [template]
    for tpl in templates:
        if not isinstance(tpl, str):
            continue
        hits = suspicious_text(tpl)
        if hits:
            r.meta["chat_template_excerpt"] = tpl[:2000]
            r.add(
                "SUSPICIOUS_CHAT_TEMPLATE",
                Severity.HIGH,
                "chat template contains command-like text: %s" % ", ".join(sorted(hits)),
            )
            break

    other = {}
    for key, value in kv.items():
        if key == "tokenizer.chat_template":
            continue
        if isinstance(value, str) and len(value) < 200_000:
            hits = suspicious_text(value)
            if hits:
                other[key] = sorted(hits)
    if other:
        r.add(
            "SUSPICIOUS_METADATA",
            Severity.MEDIUM,
            "metadata contains suspicious terms: %s" % ", ".join(sorted(other)),
        )

    scan_from = end_max if end_max else data_start
    for finder, label, code in ((find_pe, "PE", "EMBEDDED_PE"), (find_elf, "ELF", "EMBEDDED_ELF")):
        offsets = finder(path, scan_from, size)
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
