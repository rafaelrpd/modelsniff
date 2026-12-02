from __future__ import annotations

from samples import pickle_clean, pickle_rce

from modelvet.core import Severity
from modelvet.detect import analyze_file


def test_rce_in_protocol_2_pickle(tmpfile):
    path = pickle_rce(tmpfile("evil.pkl"), protocol=2)
    result = analyze_file(path)
    assert "PICKLE_RCE" in result.codes
    assert result.severity == Severity.HIGH


def test_rce_in_protocol_4_pickle_uses_stack_global(tmpfile):
    path = pickle_rce(tmpfile("evil4.pkl"), protocol=4)
    result = analyze_file(path)
    assert "PICKLE_RCE" in result.codes
    assert any("system" in g for g in result.meta.get("globals", []))


def test_clean_pickle_is_not_flagged(tmpfile):
    path = pickle_clean(tmpfile("clean.pkl"))
    result = analyze_file(path)
    assert result.findings == []


def test_pickle_is_never_executed(tmpfile, monkeypatch):
    marker = tmpfile("pwned.txt")

    class Bomb:
        def __reduce__(self):
            return (open, (str(marker), "w"))

    import pickle

    path = tmpfile("bomb.pkl")
    path.write_bytes(pickle.dumps(Bomb(), protocol=4))
    result = analyze_file(path)
    assert "PICKLE_RCE" in result.codes
    assert not marker.exists()
