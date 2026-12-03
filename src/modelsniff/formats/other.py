"""Formats we can identify but not deeply verify, plus unknown binaries.

For anything that is not a recognised model format we stream the whole file
looking for embedded executables and scripts. The scan is bounded by an
optional byte limit; when a file exceeds it, the first and last halves are
scanned and the skipped middle is reported as ``SCAN_TRUNCATED``.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

from ..core import Result, Severity
from ..execscan import SEVERITY_HIGH, scan_executables

__all__ = ["analyze", "by_magic", "DEFAULT_MAX_SCAN_BYTES"]

# None means "scan the whole file". Set an int to bound very large files.
DEFAULT_MAX_SCAN_BYTES: Optional[int] = None

MAGIC_FORMATS = {
    b"\x89HDF\r\n\x1a\n": "hdf5",
    b"TFL3": "tflite",
    b"\x93NUMPY": "numpy",
    b"SQLite format 3\x00": "sqlite",
    b"BPLIST": "coreml-plist",
}

_VERIFIED = ("hdf5", "tflite", "numpy", "coreml-plist", "sqlite")


def by_magic(head: bytes) -> Optional[str]:
    for magic, name in MAGIC_FORMATS.items():
        if head.startswith(magic):
            return name
    return None


def analyze(
    path: Path,
    size: int,
    name: str = "unknown",
    max_scan_bytes: Optional[int] = None,
) -> Result:
    r = Result(path, size, name)
    if name in _VERIFIED:
        r.add(
            "NOT_VERIFIED",
            Severity.LOW,
            "format recognised but end-of-file is not verified",
        )

    limit = DEFAULT_MAX_SCAN_BYTES if max_scan_bytes is None else max_scan_bytes
    regions, skipped = _regions(size, limit)
    if skipped:
        r.add(
            "SCAN_TRUNCATED",
            Severity.MEDIUM,
            "%d of %d bytes were not inspected (--max-scan)" % (skipped, size),
        )

    for start, end in regions:
        for hit in scan_executables(path, start, end):
            severity = Severity.HIGH if hit.severity == SEVERITY_HIGH else Severity.MEDIUM
            r.add(
                hit.code,
                severity,
                "%s at offset %d (%s)" % (hit.detail, hit.offset, hit.code),
            )
    return r


def _regions(size: int, limit: Optional[int]) -> Tuple[List[Tuple[int, int]], int]:
    if limit is None or size <= limit:
        return [(0, size)], 0
    half = max(1, limit // 2)
    regions = [(0, half), (size - half, size)]
    inspected = sum(end - start for start, end in regions)
    return regions, size - inspected
