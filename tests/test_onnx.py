from __future__ import annotations

from samples import pe_stub

from modelsniff.core import Severity
from modelsniff.detect import analyze_file


def _write(tmp_path, name: str, payload: bytes):
    target = tmp_path / name
    target.write_bytes(payload)
    return target


def test_minimal_valid_onnx_is_clean(tmp_path):
    target = _write(tmp_path, "ok.onnx", b"\x08\x07")
    result = analyze_file(target)
    assert result.format == "onnx"
    assert result.findings == []


def test_valid_onnx_with_string_field_is_clean(tmp_path):
    target = _write(tmp_path, "ok2.onnx", b"\x08\x07\x12\x03abc")
    result = analyze_file(target)
    assert result.findings == []


def test_trailing_bytes_are_positive_and_medium(tmp_path):
    target = _write(tmp_path, "trail.onnx", b"\x08\x07\x12\x03abc" + b"MZ\x90\x00trailing")
    result = analyze_file(target)

    assert "TRAILING_DATA" in result.codes
    assert result.severity == Severity.MEDIUM

    message = next(f.message for f in result.findings if f.code == "TRAILING_DATA")
    count = int(message.split()[0])
    assert count > 0
    assert count <= target.stat().st_size


def test_trailing_executable_is_high(tmp_path):
    target = _write(tmp_path, "pe.onnx", b"\x08\x07" + pe_stub())
    result = analyze_file(target)
    assert "EMBEDDED_PE" in result.codes
    assert result.severity == Severity.HIGH


def test_malformed_protobuf_is_invalid_format(tmp_path):
    target = _write(tmp_path, "bad.onnx", b"\xff\xff\xff\xff")
    result = analyze_file(target)
    assert "INVALID_FORMAT" in result.codes
    assert result.severity == Severity.HIGH


def test_all_zero_bytes_are_invalid_format(tmp_path):
    target = _write(tmp_path, "zeros.onnx", b"\x00" * 32)
    result = analyze_file(target)
    assert "INVALID_FORMAT" in result.codes
