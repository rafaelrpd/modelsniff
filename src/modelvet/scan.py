"""Filesystem walking and the public ``scan`` entry point."""

from __future__ import annotations

import os
import zipfile
from pathlib import Path
from typing import Callable, Iterator, List, Optional, Sequence, Set

from .core import Result, Severity
from .detect import analyze_file

__all__ = [
    "MODEL_EXTENSIONS",
    "scan",
    "default_roots",
    "system_excludes",
    "iter_candidates",
]

MODEL_EXTENSIONS: Set[str] = {
    ".gguf", ".ggml", ".safetensors", ".ckpt", ".pt", ".pth", ".bin", ".onnx",
    ".pkl", ".pickle", ".joblib", ".h5", ".hdf5", ".tflite", ".mlmodel",
    ".npz", ".npy", ".msgpack", ".pdparams", ".engine", ".litertlm", ".sft",
}

_GGML_MAGICS = (b"lmgg", b"fmgg", b"nmgg", b"gmgg")
_PICKLE_HEADERS = (b"\x80\x02", b"\x80\x03", b"\x80\x04", b"\x80\x05")
_HDF5_MAGIC = b"\x89HDF\r\n\x1a\n"
_ZIP_MAGIC = b"PK\x03\x04"


def default_roots() -> List[str]:
    """All fixed volumes on Windows, ``/`` elsewhere."""
    if os.name == "nt":
        roots = [f"{c}:\\" for c in "CDEFGHIJKLMNOPQRSTUVWXYZ" if os.path.exists(f"{c}:\\")]
        return roots or [os.getcwd()]
    return ["/"]


def system_excludes() -> Set[str]:
    """Directories that never contain user models and are expensive to walk."""
    if os.name == "nt":
        win = os.environ.get("WINDIR", r"C:\Windows")
        paths = {win, os.path.join(win, "WinSxS"), os.path.join(win, "System32", "DriverStore")}
        return {os.path.normcase(os.path.abspath(p)) for p in paths}
    return {
        "/proc", "/sys", "/dev", "/run", "/snap", "/var/lib/docker",
        "/System/Volumes/Data", "/private/var/vm",
    }


def iter_candidates(
    paths: Sequence[str],
    min_size: int = 0,
    excludes: Optional[Set[str]] = None,
    follow_links: bool = False,
    on_missing: Optional[Callable[[str], None]] = None,
) -> Iterator[Path]:
    excludes = excludes or set()
    seen: Set[str] = set()
    for raw in paths:
        root = Path(raw)
        if root.is_file():
            # An explicitly named file is always analysed: no extension or
            # size filter applies to what the user asked for by name.
            key = os.path.normcase(os.path.abspath(root))
            if key not in seen:
                seen.add(key)
                yield root
            continue
        if not root.is_dir():
            if on_missing:
                on_missing(str(root))
            continue
        for path in _walk(root, excludes, follow_links):
            key = os.path.normcase(os.path.abspath(path))
            if key in seen:
                continue
            seen.add(key)
            try:
                size = path.stat().st_size
            except OSError:
                # Let the scan report it as UNREADABLE instead of hiding it.
                if path.suffix.lower() in MODEL_EXTENSIONS:
                    yield path
                continue
            if size < min_size:
                continue
            if path.suffix.lower() not in MODEL_EXTENSIONS and not sniff_unknown(path, size):
                continue
            yield path


def sniff_unknown(path: Path, size: int) -> bool:
    """Cheap content check for model formats hidden behind an unknown extension.

    Only unambiguous magics are accepted. The safetensors length heuristic is
    deliberately excluded: on random files it produces false positives.
    """
    if size <= 0:
        return False
    try:
        with open(path, "rb") as handle:
            head = handle.read(16)
    except OSError:
        return False
    if head[:4] == b"GGUF":
        return True
    if head[:4] in _GGML_MAGICS:
        return True
    if head[:8] == _HDF5_MAGIC:
        return True
    if head[:2] in _PICKLE_HEADERS:
        return True
    if head[:4] == _ZIP_MAGIC:
        return _zip_looks_like_checkpoint(path)
    return False


def _zip_looks_like_checkpoint(path: Path) -> bool:
    """A zip is interesting only when it carries a pickle index."""
    try:
        with zipfile.ZipFile(path) as archive:
            for name in archive.namelist():
                lowered = name.lower()
                if lowered.endswith((".pkl", ".pickle")):
                    return True
                if ".pkl." in lowered or ".pickle." in lowered:
                    return True
    except Exception:  # noqa: BLE001 - a broken zip is simply not a hit here
        return False
    return False


def _walk(root: Path, excludes: Set[str], follow_links: bool) -> Iterator[Path]:
    for dirpath, dirnames, filenames in os.walk(root, topdown=True, followlinks=follow_links):
        kept = []
        for name in dirnames:
            full = os.path.join(dirpath, name)
            key = os.path.normcase(os.path.abspath(full)) if os.name == "nt" else full
            if key in excludes or name.startswith("$Recycle"):
                continue
            if not follow_links and os.path.islink(full):
                continue
            kept.append(name)
        dirnames[:] = kept
        for name in filenames:
            yield Path(dirpath, name)


def scan(
    paths: Sequence[str],
    min_size: int = 0,
    excludes: Optional[Set[str]] = None,
    follow_links: bool = False,
    on_progress: Optional[Callable[[Path], None]] = None,
    on_missing: Optional[Callable[[str], None]] = None,
    max_scan_bytes: Optional[int] = None,
) -> Iterator[Result]:
    for path in iter_candidates(paths, min_size, excludes, follow_links, on_missing):
        if on_progress:
            on_progress(path)
        try:
            yield analyze_file(path, max_scan_bytes)
        except Exception as exc:  # noqa: BLE001 - one bad file must not end the scan
            yield _unreadable(path, exc)


def _unreadable(path: Path, exc: BaseException) -> Result:
    """Turn any per-file failure into a finding so the scan keeps going."""
    try:
        size = path.stat().st_size
    except OSError:
        size = 0
    result = Result(path=path, size=size, format="unknown")
    detail = str(exc).strip()
    result.add(
        "UNREADABLE",
        Severity.MEDIUM,
        "could not inspect file: %s%s" % (type(exc).__name__, ": " + detail if detail else ""),
    )
    return result
