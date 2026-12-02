from __future__ import annotations

import pickle

from samples import make_torch_zip, pe_stub

from modelvet.core import Severity
from modelvet.detect import analyze_file


def test_clean_torch_zip(tmpfile):
    payload = pickle.dumps({"x": 1}, protocol=4)
    path = make_torch_zip(tmpfile("evil.pt"), payload)
    result = analyze_file(path)
    assert result.format == "pytorch-zip"
    assert result.findings == []


def test_torch_zip_rce_detected(tmpfile):
    import os

    class Evil:
        def __reduce__(self):
            return (os.system, ("calc.exe",))

    path = make_torch_zip(tmpfile("rce.pt"), pickle.dumps(Evil(), protocol=2))
    result = analyze_file(path)
    assert "PICKLE_RCE" in result.codes
    assert result.severity == Severity.HIGH


def test_zip_trailing_data(tmpfile):
    payload = pickle.dumps({"x": 1}, protocol=4)
    path = make_torch_zip(tmpfile("trail.pt"), payload, extra_trailing=b"\x00" * 256)
    result = analyze_file(path)
    assert "TRAILING_DATA" in result.codes


def test_zip_with_appended_executable(tmpfile):
    payload = pickle.dumps({"x": 1}, protocol=4)
    path = make_torch_zip(tmpfile("pe.pt"), payload, extra_trailing=pe_stub())
    result = analyze_file(path)
    assert "EMBEDDED_PE" in result.codes
    assert result.severity == Severity.HIGH
