from __future__ import annotations

import os
import pickle

from samples import (
    make_torch_zip,
    make_zip,
    pe_stub,
    set_first_entry_compression,
    set_first_entry_flags,
)

from modelsniff.core import Severity
from modelsniff.detect import analyze_file
from modelsniff.formats import torchzip


class Evil:
    def __reduce__(self):
        return (os.system, ("calc.exe",))


def _evil(protocol: int = 2) -> bytes:
    return pickle.dumps(Evil(), protocol=protocol)


def _clean() -> bytes:
    return pickle.dumps({"x": 1}, protocol=4)


# ---------------------------------------------------------------- basics


def test_clean_torch_zip(tmpfile):
    path = make_torch_zip(tmpfile("clean.pt"), _clean())
    result = analyze_file(path)
    assert result.format == "pytorch-zip"
    assert result.findings == []


def test_torch_zip_rce_detected(tmpfile):
    path = make_torch_zip(tmpfile("rce.pt"), _evil(protocol=2))
    result = analyze_file(path)
    assert "PICKLE_RCE" in result.codes
    assert result.severity == Severity.HIGH


def test_zip_trailing_data(tmpfile):
    path = make_torch_zip(tmpfile("trail.pt"), _clean(), extra_trailing=b"\x00" * 256)
    result = analyze_file(path)
    assert "TRAILING_DATA" in result.codes


def test_zip_with_appended_executable(tmpfile):
    path = make_torch_zip(tmpfile("pe.pt"), _clean(), extra_trailing=pe_stub())
    result = analyze_file(path)
    assert "EMBEDDED_PE" in result.codes
    assert result.severity == Severity.HIGH


# ---------------------------------------------------------------- every entry


def test_payload_in_fifth_pickle(tmpfile):
    entries = {"e%d/data.pkl" % i: _clean() for i in range(4)}
    entries["e5/evil.pkl"] = _evil()
    path = make_zip(tmpfile("five.pt"), entries)
    result = analyze_file(path)
    assert "PICKLE_RCE" in result.codes
    assert result.severity == Severity.HIGH


def test_payload_in_renamed_pickle(tmpfile):
    path = make_zip(tmpfile("renamed.pt"), {"a/data.pkl.bak": _evil(), "a/data": b"x"})
    result = analyze_file(path)
    assert "PICKLE_RCE" in result.codes


def test_payload_in_extensionless_entry(tmpfile):
    path = make_zip(tmpfile("naked.pt"), {"a/tensor_blob": _evil()})
    result = analyze_file(path)
    assert "PICKLE_RCE" in result.codes


def test_payload_in_pickle_part_suffix(tmpfile):
    path = make_zip(tmpfile("part.pt"), {"a/model.pickle.part": _evil()})
    result = analyze_file(path)
    assert "PICKLE_RCE" in result.codes


# ---------------------------------------------------------------- errors


def test_encrypted_entry_reports_unreadable(tmpfile):
    path = make_zip(tmpfile("enc.pt"), {"a/data.pkl": _clean()})
    set_first_entry_flags(path, bit=0x40)
    result = analyze_file(path)
    assert "PICKLE_UNREADABLE" in result.codes
    assert result.severity == Severity.MEDIUM


def test_unsupported_compression_reports_unreadable(tmpfile):
    path = make_zip(tmpfile("method.pt"), {"a/data.pkl": _clean()})
    set_first_entry_compression(path, method=99)
    result = analyze_file(path)
    assert "PICKLE_UNREADABLE" in result.codes
    assert result.severity == Severity.MEDIUM


# ---------------------------------------------------------------- budgets


def test_byte_budget_emits_incomplete(tmpfile, monkeypatch):
    monkeypatch.setattr(torchzip, "MAX_TOTAL_SCAN_BYTES", 8)
    path = make_zip(tmpfile("budget.pt"), {"a/data.pkl": _clean(), "b/x.pkl": _evil()})
    result = analyze_file(path)
    assert "PICKLE_SCAN_INCOMPLETE" in result.codes
    assert "PICKLE_RCE" not in result.codes


def test_entry_budget_emits_incomplete(tmpfile, monkeypatch):
    monkeypatch.setattr(torchzip, "MAX_ENTRIES", 2)
    entries = {"a/data.pkl": _clean(), "b/x.pkl": _clean(), "c/y.pkl": _evil()}
    path = make_zip(tmpfile("many.pt"), entries)
    result = analyze_file(path)
    assert "PICKLE_SCAN_INCOMPLETE" in result.codes


# ---------------------------------------------------------------- no pickle


def test_no_pickle_only_when_nothing_looks_like_one(tmpfile):
    path = make_zip(tmpfile("weights.pt"), {"a/weights.bin": b"\x00" * 64})
    result = analyze_file(path)
    assert "NO_PICKLE" in result.codes


def test_extensionless_pickle_suppresses_no_pickle(tmpfile):
    path = make_zip(tmpfile("naked2.pt"), {"a/blob": _clean()})
    result = analyze_file(path)
    assert "NO_PICKLE" not in result.codes
