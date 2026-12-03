from __future__ import annotations

import struct

from samples import make_safetensors, pe_stub

from modelsniff.core import Severity
from modelsniff.detect import analyze_file


def test_clean_safetensors_has_no_findings(tmpfile):
    path = make_safetensors(tmpfile("clean.safetensors"))
    result = analyze_file(path)
    assert result.format == "safetensors"
    assert result.findings == []
    assert result.severity == Severity.NONE
    assert result.meta["tensors"] == 1


def test_appended_bytes_are_reported(tmpfile):
    path = make_safetensors(tmpfile("trailing.safetensors"), extra=b"\x00" * 4096)
    result = analyze_file(path)
    assert "TRAILING_DATA" in result.codes
    assert result.meta["trailing_bytes"] == 4096


def test_appended_pe_is_high_severity(tmpfile):
    path = make_safetensors(tmpfile("pe.safetensors"), extra=pe_stub())
    result = analyze_file(path)
    assert "EMBEDDED_PE" in result.codes
    assert result.severity == Severity.HIGH


def test_truncated_file_is_high_severity(tmpfile):
    path = make_safetensors(tmpfile("short.safetensors"), count=8)
    raw = path.read_bytes()
    path.write_bytes(raw[:-8])
    result = analyze_file(path)
    assert "TRUNCATED" in result.codes
    assert result.severity == Severity.HIGH


def test_invalid_header_is_flagged(tmpfile):
    path = tmpfile("bad.safetensors")
    path.write_bytes(struct.pack("<Q", 64) + b"not json" + b"\x00" * 200)
    result = analyze_file(path)
    assert "INVALID_FORMAT" in result.codes
    assert result.severity == Severity.HIGH
