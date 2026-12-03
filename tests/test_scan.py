from __future__ import annotations

import importlib

import pytest
from samples import make_safetensors, pe_stub

from modelvet.cli import main
from modelvet.core import Severity
from modelvet.scan import scan

scan_module = importlib.import_module("modelvet.scan")


def _broken_zip(path):
    path.write_bytes(b"PK\x03\x04" + b"not a zip at all" * 20)
    return path


def test_one_bad_file_does_not_abort_scan(tmp_path):
    good = make_safetensors(tmp_path / "good.safetensors", extra=pe_stub())
    bad = _broken_zip(tmp_path / "broken.pt")

    results = list(scan([str(tmp_path)], min_size=0))
    by_name = {r.path.name: r for r in results}

    assert by_name[good.name].severity == Severity.HIGH
    assert "UNREADABLE" in by_name[bad.name].codes
    assert by_name[bad.name].severity == Severity.MEDIUM


@pytest.mark.parametrize("error", [RuntimeError("kaboom"), PermissionError("denied")])
def test_unexpected_exception_becomes_medium(tmp_path, monkeypatch, error):
    target = make_safetensors(tmp_path / "m.safetensors")

    def boom(_path):
        raise error

    monkeypatch.setattr(scan_module, "analyze_file", boom)
    results = list(scan([str(target)], min_size=0))

    assert len(results) == 1
    finding = results[0].findings[0]
    assert finding.code == "UNREADABLE"
    assert finding.severity == Severity.MEDIUM
    assert type(error).__name__ in finding.message
    assert str(error) in finding.message


def test_cli_keeps_scanning_and_exits_with_worst(tmp_path, capsys):
    make_safetensors(tmp_path / "evil.safetensors", extra=pe_stub())
    _broken_zip(tmp_path / "broken.pt")

    code = main(["audit", str(tmp_path), "--min-size", "0", "-q"])
    output = capsys.readouterr().out

    assert code == 2
    assert "EMBEDDED_PE" in output
    assert "UNREADABLE" in output
    assert "Traceback" not in output
