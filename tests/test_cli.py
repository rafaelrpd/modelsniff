from __future__ import annotations

import hashlib
import json

from samples import make_gguf, make_safetensors, pe_stub

from modelsniff.cli import main, parse_size

CLEAN_META = {"general.architecture": "llama"}
CLEAN_TENSOR = [("w", [4], 0)]


def test_parse_size():
    assert parse_size("0.1M") == 104857
    assert parse_size("1GiB") == 1024 ** 3
    assert parse_size("512") == 512


def test_audit_clean_directory_exits_zero(tmpfile, capsys):
    path = make_safetensors(tmpfile("m.safetensors"))
    code = main(["audit", str(path.parent), "--min-size", "0", "-q"])
    assert code == 0
    assert "FINDINGS (0)" in capsys.readouterr().out


def test_audit_finds_appended_payload_and_exits_two(tmpfile, capsys):
    make_safetensors(tmpfile("evil.safetensors"), extra=pe_stub())
    code = main(["audit", str(tmpfile("evil.safetensors")), "--min-size", "0", "-q"])
    assert code == 2
    assert "EMBEDDED_PE" in capsys.readouterr().out


def test_audit_json_is_machine_readable(tmpfile, capsys):
    make_safetensors(tmpfile("m.safetensors"))
    code = main(
        ["audit", str(tmpfile("m.safetensors")), "--min-size", "0", "-q", "--format", "json"]
    )
    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert payload[0]["format"] == "safetensors"


def test_audit_sarif_shape(tmpfile, capsys):
    make_safetensors(tmpfile("evil.safetensors"), extra=pe_stub())
    main(["audit", str(tmpfile("evil.safetensors")), "--min-size", "0", "-q", "--format", "sarif"])
    document = json.loads(capsys.readouterr().out)
    assert document["version"] == "2.1.0"
    rules = {r["ruleId"] for r in document["runs"][0]["results"]}
    assert "EMBEDDED_PE" in rules


def test_hash_matches_hashlib(tmpfile, capsys):
    path = tmpfile("x.bin")
    path.write_bytes(b"sample-bytes")
    code = main(["hash", str(path)])
    assert code == 0
    assert capsys.readouterr().out.strip() == hashlib.sha256(b"sample-bytes").hexdigest()


def test_gguf_trailing_is_reported_by_cli(tmpfile, capsys):
    path = make_gguf(
        tmpfile("evil.gguf"),
        metadata=CLEAN_META,
        tensors=CLEAN_TENSOR,
        data=b"\x00" * 16,
        trailing=b"\x00" * 100_000,
    )
    code = main(["audit", str(path), "--min-size", "0", "-q"])
    assert code == 2
    assert "TRAILING_DATA" in capsys.readouterr().out


def test_sarif_with_relative_path(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    make_safetensors(tmp_path / "evil.safetensors", extra=pe_stub())

    code = main(["audit", ".", "--min-size", "0", "-q", "--format", "sarif"])
    document = json.loads(capsys.readouterr().out)

    assert code == 2
    assert document["version"] == "2.1.0"
    results = document["runs"][0]["results"]
    assert results
    uri = results[0]["locations"][0]["physicalLocation"]["artifactLocation"]["uri"]
    assert uri.startswith("file:")
    assert "evil.safetensors" in uri
    assert "EMBEDDED_PE" in {r["ruleId"] for r in results}
