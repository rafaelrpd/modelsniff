"""Detect the real format from content and dispatch to the right analyzer."""

from __future__ import annotations

import os
import struct
from pathlib import Path
from typing import Optional

from .core import ModelParseError, Result, Severity
from .formats import ggml, gguf, onnx, safetensors, torchzip
from .formats.other import analyze as analyze_other
from .formats.other import by_magic
from .formats.pickle_scan import MAX_PICKLE_BYTES, scan_bytes

__all__ = ["analyze_file", "sniff"]

PICKLE_PROTOCOLS = (b"\x80\x02", b"\x80\x03", b"\x80\x04", b"\x80\x05")


def sniff(path: Path) -> str:
    """Cheap identification from the leading bytes."""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        head = f.read(16)
    if head[:4] == b"GGUF":
        return "gguf"
    if head[:4] in ggml.MAGICS:
        return "ggml"
    if len(head) >= 8:
        n = struct.unpack("<Q", head[:8])[0]
        # A plausible header length is enough to attempt safetensors, but only
        # when the header actually starts with "{" or the name says so. Without
        # that, arbitrary binaries whose first 8 bytes happen to be a small
        # number (a PE starting with "MZ" is one) would be misread.
        plausible = 2 < n < safetensors.MAX_HEADER and n + 8 <= size
        if plausible and (head[8:9] == b"{" or path.suffix.lower() == ".safetensors"):
            return "safetensors"
    if head[:4] == b"PK\x03\x04":
        return "zip"
    if head[:2] in PICKLE_PROTOCOLS:
        return "pickle"
    magic = by_magic(head)
    if magic:
        return magic
    return ""


def analyze_file(path: Path, max_scan_bytes: Optional[int] = None) -> Result:
    """Analyse one file. Never executes or imports anything from it."""
    path = Path(path)
    size = os.path.getsize(path)
    kind = sniff(path)

    if kind == "gguf":
        return gguf.analyze(path, size)
    if kind == "ggml":
        return ggml.analyze(path, size)
    if kind == "safetensors":
        try:
            return safetensors.analyze(path, size)
        except ModelParseError as exc:
            r = Result(path, size, "safetensors?")
            r.add("INVALID_FORMAT", Severity.HIGH, str(exc))
            return r
    if kind == "zip":
        return torchzip.analyze(path, size)
    if kind == "pickle":
        return _analyze_pickle(path, size)
    if kind:
        return analyze_other(path, size, kind, max_scan_bytes)

    ext = path.suffix.lower()
    if ext == ".onnx":
        try:
            return onnx.analyze(path, size)
        except ModelParseError as exc:
            r = Result(path, size, "onnx?")
            r.add("INVALID_FORMAT", Severity.MEDIUM, str(exc))
            return r
    if ext in (".mlmodel", ".mlpackage"):
        return Result(path, size, "coreml")
    return analyze_other(path, size, "unknown", max_scan_bytes)


def _analyze_pickle(path: Path, size: int) -> Result:
    r = Result(path, size, "pickle")
    with open(path, "rb") as f:
        data = f.read(min(size, MAX_PICKLE_BYTES))
    scan = scan_bytes(data)
    if scan.dangerous:
        r.meta["globals"] = scan.dangerous[:10]
        r.add("PICKLE_RCE", Severity.HIGH, "pickle calls %s when loaded" % ", ".join(scan.dangerous[:4]))
    if scan.unknown:
        r.meta.setdefault("unknown_globals", []).extend(scan.unknown[:10])
        r.add(
            "PICKLE_UNKNOWN_GLOBAL",
            Severity.MEDIUM,
            "pickle calls non-allowlisted global(s): %s" % ", ".join(scan.unknown[:4]),
        )
    if scan.third_party:
        r.meta.setdefault("third_party_globals", []).extend(scan.third_party[:10])
        r.add(
            "PICKLE_THIRD_PARTY_GLOBAL",
            Severity.LOW,
            "pickle calls known third-party global(s): %s" % ", ".join(scan.third_party[:4]),
        )
    if scan.trusted:
        r.meta.setdefault("trusted_globals", []).extend(scan.trusted[:20])
    if scan.skipped_segments:
        r.meta["skipped_segments"] = scan.skipped_segments[:10]
    if scan.error:
        r.add("PICKLE_UNREADABLE", Severity.MEDIUM, scan.error)
    if scan.truncated:
        r.add(
            "PICKLE_TRUNCATED",
            Severity.MEDIUM,
            "pickle exceeds the inspection limit; the scan may be incomplete",
        )
    if scan.globals:
        r.meta.setdefault("referenced_globals", sorted(set(scan.globals))[:20])
    return r
