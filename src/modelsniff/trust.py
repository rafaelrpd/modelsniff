"""Hugging Face reputation check and local hash verification.

Only the public HF API is used. No authentication is required for public
repositories; set ``HF_TOKEN`` for gated ones you have accepted.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

__all__ = [
    "TrustReport",
    "check_repo",
    "parse_repo",
    "sha256_file",
    "OFFICIAL_PUBLISHERS",
    "KNOWN_COMMUNITY",
]

API = "https://huggingface.co/api"

# Publishers who own the models they publish.
OFFICIAL_PUBLISHERS = {
    "meta-llama", "facebook", "google", "google-deepmind", "mistralai", "microsoft",
    "nvidia", "openai", "stabilityai", "black-forest-labs", "runwayml", "deepseek-ai",
    "thudm", "baidu", "tencent", "tencent-hunyuan", "bytedance", "bytedance-seed",
    "qwen", "alibaba", "baai", "allenai", "eleutherai", "togethercomputer",
    "databricks", "ibm-granite", "bigcode", "tiiuae", "coherelabs", "cohereforai",
    "liquidai", "moonshotai", "zai-org", "openbmb", "internlm", "01-ai", "upstage",
    "nomic-ai", "jinaai", "sentence-transformers", "sberbank-ai", "salesforce",
    "apple", "amazon", "ai21labs", "writer", "lighton", "huggingfaceh4",
    "huggingface", "lllyasviel", "comfyanonymous", "comfy-org", "kijai", "city96",
    "openai-community", "stepfun-ai", "inclusionai", "rednote-hilab",
    "meituan-longcat", "skywork", "opengvlab", "wan-video", "klingteam",
    "indexteam", "rhymes-ai", "shanghaiai", "shanghai-ai-lab", "tencentarc",
    "sczhou", "xinntao", "open-mmlab", "ultralytics", "vladmandic", "lambdalabs",
    "openchat", "princeton-nlp", "lmsys", "berkeley-nest", "hf-audio",
    "facebookresearch",
}

# Repackers and quantizers with a track record. Not the model author.
KNOWN_COMMUNITY = {
    "thebloke", "bartowski", "unsloth", "mradermacher", "bullerwins",
    "lmstudio-community", "ggml-org", "quantfactory", "nightmedia",
    "maziyarpanahi", "duyntnet", "prunaai", "ai-forever", "second-state",
    "richarderkhov", "lone-striker", "itlwas", "vago",
}

UNSAFE_EXTENSIONS = (
    ".pt", ".pth", ".ckpt", ".pkl", ".pickle", ".joblib", ".bin", ".h5",
)
SAFE_EXTENSIONS = (".safetensors", ".gguf", ".onnx", ".mlmodel", ".tflite", ".npz")


@dataclass
class TrustReport:
    repo: str
    publisher: str
    tier: str
    namespace_type: str = "unknown"
    account_age_days: Optional[int] = None
    followers: int = 0
    account_models: int = 0
    repo_age_days: Optional[int] = None
    downloads: int = 0
    likes: int = 0
    gated: bool = False
    license: str = ""
    commit: str = ""
    score: int = 0
    verdict: str = "OK"
    reasons: List[str] = field(default_factory=list)
    files: List[str] = field(default_factory=list)
    safetensors: List[str] = field(default_factory=list)
    gguf: List[str] = field(default_factory=list)
    unsafe: List[str] = field(default_factory=list)
    lfs: Dict[str, str] = field(default_factory=dict)
    sizes: Dict[str, int] = field(default_factory=dict)

    @property
    def exit_code(self) -> int:
        return {"OK": 0, "CAUTION": 1, "HIGH CAUTION": 1, "AVOID": 2}[self.verdict]

    def to_dict(self) -> Dict[str, Any]:
        data = dict(self.__dict__)
        data["exit_code"] = self.exit_code
        return data


def parse_repo(target: str) -> str:
    match = re.search(r"huggingface\.co/([^/]+/[^/?#]+)", target)
    if match:
        repo = match.group(1)
    elif re.fullmatch(r"[\w.\-]+/[\w.\-]+", target):
        repo = target
    else:
        raise ValueError('expected "author/repo" or a huggingface.co URL, got %r' % target)
    return repo.removesuffix(".git")


def _get(url: str, token: Optional[str] = None, timeout: int = 20) -> Any:
    headers = {"User-Agent": "modelsniff/0.1 (+https://github.com/rafaelrpd/modelsniff)"}
    token = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        headers["Authorization"] = "Bearer " + token
    request = Request(url, headers=headers)
    with urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def _days_since(iso: Optional[str]) -> Optional[int]:
    if not iso:
        return None
    try:
        moment = datetime.fromisoformat(iso.replace("Z", "+00:00"))
    except ValueError:
        return None
    return (datetime.now(timezone.utc) - moment).days


def check_repo(repo: str, token: Optional[str] = None, timeout: int = 20) -> TrustReport:
    repo = parse_repo(repo)
    publisher = repo.split("/")[0]

    try:
        model = _get(f"{API}/models/{repo}?blobs=true", token, timeout)
    except HTTPError as exc:
        if exc.code in (401, 403):
            raise PermissionError(
                "%s: gated or private; accept the licence and set HF_TOKEN (HTTP %d)"
                % (repo, exc.code)
            ) from exc
        if exc.code == 404:
            raise LookupError("%s: repository not found (HTTP 404)" % repo) from exc
        raise LookupError(
            "%s: unexpected response from Hugging Face (HTTP %d)" % (repo, exc.code)
        ) from exc
    except URLError as exc:
        raise ConnectionError("cannot reach huggingface.co: %s" % exc.reason) from exc

    account: Dict[str, Any] = {}
    namespace_type = "unknown"
    for kind, label in (("organizations", "org"), ("users", "user")):
        try:
            account = _get(f"{API}/{kind}/{publisher}/overview", token, timeout)
            namespace_type = label
            break
        except (HTTPError, URLError):
            continue

    tier = "unknown"
    if publisher.lower() in OFFICIAL_PUBLISHERS:
        tier = "official"
    elif publisher.lower() in KNOWN_COMMUNITY:
        tier = "known-community"

    suffixes = model.get("siblings", [])
    files = [s["rfilename"] for s in suffixes]
    lfs = {s["rfilename"]: s["lfs"]["sha256"] for s in suffixes if s.get("lfs", {}).get("sha256")}
    sizes = {
        s["rfilename"]: s.get("size") or s.get("lfs", {}).get("size", 0) for s in suffixes
    }

    safetensors = [f for f in files if f.lower().endswith(".safetensors")]
    gguf = [f for f in files if f.lower().endswith(".gguf")]
    unsafe = [f for f in files if f.lower().endswith(UNSAFE_EXTENSIONS)]
    weights = [f for f in files if f.lower().endswith(SAFE_EXTENSIONS + UNSAFE_EXTENSIONS)]

    repo_days = _days_since(model.get("createdAt"))
    account_days = _days_since(account.get("createdAt"))
    downloads = int(model.get("downloads", 0) or 0)
    likes = int(model.get("likes", 0) or 0)
    followers = int(account.get("numFollowers", 0) or 0)
    account_models = int(account.get("numModels", 0) or 0)

    score = 0
    reasons: List[str] = []

    if tier == "unknown":
        if account_days is not None and account_days < 30:
            score += 3
            reasons.append("account created %d days ago" % account_days)
        elif account_days is not None and account_days < 180:
            score += 2
            reasons.append("account is %d days old" % account_days)
        if followers < 50 and account_models < 5:
            score += 2
            reasons.append("little history (%d followers, %d models)" % (followers, account_models))
    if repo_days is not None:
        if repo_days < 7:
            score += 2
            reasons.append("repository created %d days ago" % repo_days)
        elif repo_days < 30:
            score += 1
            reasons.append("repository is %d days old" % repo_days)
    if downloads < 100:
        score += 2
        reasons.append("only %d downloads" % downloads)
    elif downloads < 1000:
        score += 1
        reasons.append("%d downloads" % downloads)
    if unsafe:
        score += 2
        reasons.append("%d weight file(s) that execute code when loaded" % len(unsafe))
    if weights and not any(
        f.lower().endswith((".safetensors", ".gguf", ".onnx")) for f in weights
    ):
        score += 1
        reasons.append("no safe weight format (safetensors/gguf/onnx)")

    if score >= 5:
        verdict = "AVOID"
    elif score >= 3:
        verdict = "HIGH CAUTION"
    elif score >= 1:
        verdict = "CAUTION"
    else:
        verdict = "OK"
    if tier == "official" and not unsafe and verdict != "AVOID":
        verdict = "CAUTION" if score >= 3 else "OK"

    card = model.get("cardData") or {}
    licence = card.get("license") or ""
    if isinstance(licence, list):
        licence = ", ".join(map(str, licence))

    return TrustReport(
        repo=repo,
        publisher=publisher,
        tier=tier,
        namespace_type=namespace_type,
        account_age_days=account_days,
        followers=followers,
        account_models=account_models,
        repo_age_days=repo_days,
        downloads=downloads,
        likes=likes,
        gated=bool(model.get("gated")),
        license=str(licence),
        commit=str(model.get("sha", ""))[:12],
        score=score,
        verdict=verdict,
        reasons=reasons,
        files=files,
        safetensors=safetensors,
        gguf=gguf,
        unsafe=unsafe,
        lfs=lfs,
        sizes=sizes,
    )


def sha256_file(path: str, chunk: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def verify_local(report: TrustReport, local: str) -> Tuple[str, str, str, bool]:
    """Return (entry, expected_sha256, actual_sha256, matches)."""
    name = os.path.basename(local).lower()
    candidates = [f for f in report.lfs if os.path.basename(f).lower() == name]
    if not candidates:
        candidates = [f for f in report.lfs if os.path.basename(f).lower() in name]
    if not candidates:
        return "", "", sha256_file(local), False
    entry = candidates[0]
    actual = sha256_file(local)
    return entry, report.lfs[entry], actual, report.lfs[entry].lower() == actual
