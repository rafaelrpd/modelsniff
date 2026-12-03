from __future__ import annotations

import importlib

import pytest
from samples import make_gguf, make_safetensors, pe_stub, pickle_rce

from modelsniff.cli import main
from modelsniff.core import Severity
from modelsniff.scan import scan

scan_module = importlib.import_module("modelsniff.scan")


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

    def boom(_path, _max_scan=None):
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


# ---------------------------------------------------------------- missing paths


def test_missing_path_exits_three(tmp_path, capsys):
    code = main(["audit", str(tmp_path / "nope_xyz"), "--min-size", "0", "-q"])
    captured = capsys.readouterr()
    assert code == 3
    assert "path not found:" in captured.err
    assert "nope_xyz" in captured.err


def test_missing_path_does_not_stop_other_paths(tmp_path, capsys):
    good = make_safetensors(tmp_path / "evil.safetensors", extra=pe_stub())
    code = main(["audit", str(tmp_path / "nope_xyz"), str(good), "--min-size", "0", "-q"])
    captured = capsys.readouterr()
    assert code == 3
    assert "EMBEDDED_PE" in captured.out


# ---------------------------------------------------------------- explicit files


def test_explicit_file_with_unknown_extension_is_analysed(tmp_path, capsys):
    evil = pickle_rce(tmp_path / "evil.dat", protocol=2)
    code = main(["audit", str(evil), "-q"])
    assert code == 2
    assert "PICKLE_RCE" in capsys.readouterr().out


def test_explicit_file_ignores_min_size(tmp_path, capsys):
    evil = pickle_rce(tmp_path / "evil.dat", protocol=2)
    code = main(["audit", str(evil), "--min-size", "10M", "-q"])
    assert code == 2
    assert "PICKLE_RCE" in capsys.readouterr().out


# ---------------------------------------------------------------- directory sniff


def test_directory_sniff_finds_extensionless_pickle(tmp_path, capsys):
    pickle_rce(tmp_path / "blob", protocol=2)
    code = main(["audit", str(tmp_path), "--min-size", "0", "-q"])
    assert code == 2
    assert "PICKLE_RCE" in capsys.readouterr().out


def test_directory_sniff_finds_extensionless_gguf(tmp_path):
    target = make_gguf(
        tmp_path / "model_blob",
        metadata={"general.architecture": "llama"},
        tensors=[("w", [4], 0)],
        data=b"\x00" * 16,
    )
    results = list(scan([str(tmp_path)], min_size=0))
    assert [r.format for r in results] == ["GGUF"]
    assert results[0].path == target


def test_directory_ignores_plain_text(tmp_path, capsys):
    (tmp_path / "notes.txt").write_text("hello", encoding="utf-8")
    code = main(["audit", str(tmp_path), "--min-size", "0", "-q"])
    captured = capsys.readouterr()
    assert code == 0
    assert "0 file(s)" in captured.out
