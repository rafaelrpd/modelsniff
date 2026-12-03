"""Adversarial cases for joblib's raw array segments.

joblib interleaves raw NumPy bytes inside the pickle stream. The scanner must
compute the segment length from the declared shape/dtype, skip exactly that,
and keep scanning. A fake wrapper may only skip what it declares, and an
unreadable declaration must never look clean.
"""

from __future__ import annotations

from modelsniff.core import Severity
from modelsniff.detect import analyze_file

DANGEROUS = b"cos\nsystem\n" + b"X\x02\x00\x00\x00id" + b"\x85R."


def _uni(text: str) -> bytes:
    raw = text.encode()
    return b"X" + len(raw).to_bytes(4, "little") + raw


def _wrapper_prefix(shape=(1,), dtype: str = "f8", alignment: int = 16) -> bytes:
    parts = [
        b"\x80\x02",
        b"cjoblib.numpy_pickle\nNumpyArrayWrapper\n",
        b")\x81",  # EMPTY_TUPLE, NEWOBJ
        b"}",  # EMPTY_DICT
        b"(",  # MARK
        _uni("shape") + b"K" + bytes([shape[0]]) + b"\x85",  # TUPLE1
        _uni("dtype") + _uni(dtype),
        _uni("numpy_array_alignment_bytes") + b"K" + bytes([alignment]),
        b"ub",  # SETITEMS, BUILD
    ]
    return b"".join(parts)


def _raw_segment(prefix: bytes, nbytes: int, alignment: int = 16) -> bytes:
    position = len(prefix)
    padding = alignment - ((position + 1) % alignment)
    return b"\x00" * (1 + padding + nbytes)


def test_dangerous_global_after_array_segment_is_high(tmp_path):
    prefix = _wrapper_prefix()
    payload = prefix + _raw_segment(prefix, 8) + DANGEROUS
    target = tmp_path / "fake.joblib"
    target.write_bytes(payload)

    result = analyze_file(target)

    assert "PICKLE_RCE" in result.codes
    assert result.severity == Severity.HIGH


def test_declared_size_beyond_eof_is_unreadable(tmp_path):
    prefix = _wrapper_prefix(shape=(64,), dtype="f8")
    target = tmp_path / "short.joblib"
    target.write_bytes(prefix + b"\x00" * 4)

    result = analyze_file(target)

    assert "PICKLE_UNREADABLE" in result.codes
    assert result.severity == Severity.MEDIUM
    assert "PICKLE_RCE" not in result.codes


def test_object_array_nested_pickle_is_scanned(tmp_path):
    prefix = _wrapper_prefix(dtype="O8")
    target = tmp_path / "object.joblib"
    target.write_bytes(prefix + b"\x80\x02" + DANGEROUS)

    result = analyze_file(target)

    assert "PICKLE_RCE" in result.codes
    assert result.severity == Severity.HIGH


def test_clean_array_wrapper_is_not_flagged(tmp_path):
    prefix = _wrapper_prefix()
    target = tmp_path / "clean.joblib"
    target.write_bytes(prefix + _raw_segment(prefix, 8) + b".")

    result = analyze_file(target)

    assert result.findings == []
    assert result.meta["skipped_segments"] == [(len(prefix), len(_raw_segment(prefix, 8)))]
