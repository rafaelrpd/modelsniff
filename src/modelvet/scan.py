"""Filesystem walking and the public ``scan`` entry point."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable, Iterable, Iterator, List, Optional, Sequence, Set

from .core import Result, Severity
from .detect import analyze_file

__all__ = ["MODEL_EXTENSIONS", "scan", "default_roots", "system_excludes"]

MODEL_EXTENSIONS: Set[str] = {
    ".gguf", ".ggml", ".safetensors", ".ckpt", ".pt", ".pth", ".bin", ".onnx",
    ".pkl", ".pickle", ".joblib", ".h5", ".hdf5", ".tflite", ".mlmodel",
    ".npz", ".npy", ".msgpack", ".pdparams", ".engine", ".litertlm", ".sft",
}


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
) -> Iterator[Path]:
    excludes = excludes or set()
    seen: Set[str] = set()
    for raw in paths:
        root = Path(raw)
        if root.is_file():
            candidates: Iterable[Path] = [root]
        else:
            candidates = _walk(root, excludes, follow_links)
        for path in candidates:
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
            if path.suffix.lower() not in MODEL_EXTENSIONS:
                continue
            yield path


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
) -> Iterator[Result]:
    for path in iter_candidates(paths, min_size, excludes, follow_links):
        if on_progress:
            on_progress(path)
        try:
            yield analyze_file(path)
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
