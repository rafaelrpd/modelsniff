from __future__ import annotations

import hashlib
from datetime import datetime, timedelta, timezone
from urllib.error import HTTPError

import pytest

from modelsniff import trust

NOW = datetime.now(timezone.utc)


def iso(days_ago: int) -> str:
    return (NOW - timedelta(days=days_ago)).isoformat().replace("+00:00", "Z")


def fake_api(model, account, org=True):
    def _get(url, token=None, timeout=20):
        if "/models/" in url:
            return model
        if "/organizations/" in url and org:
            return account
        raise HTTPError(url, 404, "not found", None, None)

    return _get


def base_model(**overrides):
    model = {
        "createdAt": iso(400),
        "downloads": 250_000,
        "likes": 900,
        "sha": "abcdef1234567890",
        "gated": False,
        "cardData": {"license": "apache-2.0"},
        "siblings": [
            {"rfilename": "model.safetensors", "lfs": {"sha256": "a" * 64, "size": 10}}
        ],
    }
    model.update(overrides)
    return model


def base_account(**overrides):
    account = {"createdAt": iso(1200), "numFollowers": 50_000, "numModels": 300}
    account.update(overrides)
    return account


def test_parse_repo_accepts_url_and_id():
    assert trust.parse_repo("Qwen/Qwen3-ASR-0.6B") == "Qwen/Qwen3-ASR-0.6B"
    assert (
        trust.parse_repo("https://huggingface.co/Qwen/Qwen3-ASR-0.6B/tree/main")
        == "Qwen/Qwen3-ASR-0.6B"
    )
    with pytest.raises(ValueError):
        trust.parse_repo("not a repo")


def test_official_publisher_is_ok(monkeypatch):
    monkeypatch.setattr(trust, "_get", fake_api(base_model(), base_account()))
    report = trust.check_repo("Qwen/tiny")
    assert report.tier == "official"
    assert report.verdict == "OK"
    assert report.exit_code == 0


def test_brand_new_account_publishing_a_famous_model_is_blocked(monkeypatch):
    model = base_model(createdAt=iso(2), downloads=12, likes=0)
    account = base_account(createdAt=iso(3), numFollowers=1, numModels=1)
    monkeypatch.setattr(trust, "_get", fake_api(model, account))
    report = trust.check_repo("totally-real-qwen/tiny")
    assert report.verdict == "AVOID"
    assert report.exit_code == 2
    assert any("days ago" in r for r in report.reasons)


def test_pickle_only_repo_is_penalised(monkeypatch):
    model = base_model(
        siblings=[
            {"rfilename": "pytorch_model.bin", "lfs": {"sha256": "b" * 64, "size": 10}},
            {"rfilename": "model.ckpt", "lfs": {"sha256": "c" * 64, "size": 10}},
        ]
    )
    monkeypatch.setattr(trust, "_get", fake_api(model, base_account()))
    report = trust.check_repo("unknown/person")
    assert report.unsafe == ["pytorch_model.bin", "model.ckpt"]
    assert any("execute code" in r for r in report.reasons)


def test_gated_repo_raises_permission_error(monkeypatch):
    def deny(url, token=None, timeout=20):
        raise HTTPError(url, 401, "unauthorized", None, None)

    monkeypatch.setattr(trust, "_get", deny)
    with pytest.raises(PermissionError):
        trust.check_repo("meta-llama/Llama-3-8B")


def test_verify_local_matches_published_hash(tmp_path):
    local = tmp_path / "model.safetensors"
    local.write_bytes(b"weights")
    digest = hashlib.sha256(b"weights").hexdigest()
    report = trust.TrustReport(repo="a/b", publisher="a", tier="official")
    report.lfs = {"model.safetensors": digest}

    entry, expected, actual, matches = trust.verify_local(report, str(local))
    assert entry == "model.safetensors"
    assert expected == actual == digest
    assert matches


def test_verify_local_detects_tampering(tmp_path):
    local = tmp_path / "model.safetensors"
    local.write_bytes(b"tampered")
    report = trust.TrustReport(repo="a/b", publisher="a", tier="official")
    report.lfs = {"model.safetensors": "0" * 64}

    _entry, _expected, _actual, matches = trust.verify_local(report, str(local))
    assert not matches


@pytest.mark.parametrize("status", [401, 403])
def test_gated_or_private_is_permission_error(monkeypatch, status):
    def deny(url, token=None, timeout=20):
        raise HTTPError(url, status, "denied", None, None)

    monkeypatch.setattr(trust, "_get", deny)
    with pytest.raises(PermissionError) as info:
        trust.check_repo("meta-llama/Llama-3-8B")

    message = str(info.value)
    assert "gated or private" in message
    assert "HTTP %d" % status in message


def test_missing_repository_is_lookup_error(monkeypatch):
    def missing(url, token=None, timeout=20):
        raise HTTPError(url, 404, "not found", None, None)

    monkeypatch.setattr(trust, "_get", missing)
    with pytest.raises(LookupError) as info:
        trust.check_repo("nobody/does-not-exist")

    message = str(info.value)
    assert "not found" in message
    assert "gated" not in message
    assert "404" in message
