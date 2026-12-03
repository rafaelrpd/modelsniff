"""Text, JSON and SARIF output."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Sequence

from .core import Result, Severity
from .trust import TrustReport

__all__ = ["human_size", "render_audit", "render_trust", "to_json", "to_sarif"]

_LABEL = {Severity.HIGH: "high", Severity.MEDIUM: "medium", Severity.LOW: "low", Severity.NONE: "-"}


def human_size(n: int) -> str:
    for unit, step in (("TiB", 1 << 40), ("GiB", 1 << 30), ("MiB", 1 << 20), ("KiB", 1 << 10)):
        if n >= step:
            return "%.1f %s" % (n / step, unit)
    return "%d B" % n


def render_audit(results: Sequence[Result], out, table: bool = True) -> None:
    models = [r for r in results if r.format not in ("unknown",)]
    if table:
        out.write("%-32s %10s  %s\n" % ("FORMAT", "SIZE", "FILE"))
        out.write("-" * 100 + "\n")
        for r in sorted(models, key=lambda x: -x.size):
            out.write("%-32s %10s  %s\n" % (r.format[:32], human_size(r.size), r.path))
        total = sum(r.size for r in models)
        out.write(
            "\n%d file(s), %d model(s), %s total\n" % (len(results), len(models), human_size(total))
        )

    problems = [r for r in results if r.severity > Severity.NONE]
    out.write("\n=== FINDINGS (%d) ===\n" % len(problems))
    if not problems:
        out.write("none.\n")
        return
    for r in sorted(problems, key=lambda x: -x.severity):
        out.write("%s\n" % r.path)
        for f in sorted(r.findings, key=lambda x: -x.severity):
            out.write("  %-6s %-24s %s\n" % (_LABEL[f.severity], f.code, f.message))


def render_trust(report: TrustReport, out) -> None:
    out.write("\n%s\n" % report.repo)
    out.write("-" * 72 + "\n")
    out.write("verdict ........... %s (score %d)\n" % (report.verdict, report.score))
    detail = "publisher=%s [%s] type=%s" % (report.publisher, report.tier, report.namespace_type)
    if report.account_age_days is not None:
        detail += " account_age=%dd" % report.account_age_days
    if report.followers:
        detail += " followers=%d" % report.followers
    out.write("publisher ......... %s\n" % detail)
    line = "repo ............. created %sd ago | downloads=%s | likes=%s" % (
        report.repo_age_days if report.repo_age_days is not None else "?",
        "{:,}".format(report.downloads),
        "{:,}".format(report.likes),
    )
    if report.gated:
        line += " | GATED"
    out.write(line + "\n")
    if report.commit:
        out.write("commit ............ %s\n" % report.commit)
    if report.license:
        out.write("license ........... %s\n" % report.license)
    if report.safetensors:
        out.write("safetensors ....... %d file(s)\n" % len(report.safetensors))
    if report.gguf:
        out.write("gguf .............. %d file(s)\n" % len(report.gguf))
    for name in report.unsafe:
        out.write("!! UNSAFE ......... %s (%s)\n" % (name, human_size(report.sizes.get(name, 0))))
    if not (report.safetensors or report.gguf or report.unsafe):
        out.write("weights ........... no recognised weight file in repo\n")
    if report.reasons:
        out.write("\nreasons:\n")
        for reason in report.reasons:
            out.write("  - %s\n" % reason)
    if report.tier == "known-community":
        out.write("\nnote: trusted third-party repack; compare against the original publisher.\n")


def to_json(results: Sequence[Result]) -> str:
    return json.dumps([r.to_dict() for r in results], indent=2, ensure_ascii=False)


def to_sarif(results: Sequence[Result]) -> str:
    rules: Dict[str, dict] = {}
    findings = []
    for result in results:
        for finding in result.findings:
            rules.setdefault(
                finding.code,
                {
                    "id": finding.code,
                    "name": finding.code,
                    "shortDescription": {"text": finding.code.replace("_", " ").title()},
                    "defaultConfiguration": {"level": _level(finding.severity)},
                },
            )
            findings.append(
                {
                    "ruleId": finding.code,
                    "level": _level(finding.severity),
                    "message": {"text": finding.message},
                    "locations": [
                        {
                            "physicalLocation": {
                                "artifactLocation": {"uri": _artifact_uri(result.path)}
                            }
                        }
                    ],
                }
            )
    document = {
        "version": "2.1.0",
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "modelsniff",
                        "informationUri": "https://github.com/rafaelrpd/modelsniff",
                        "rules": list(rules.values()),
                    }
                },
                "results": findings,
            }
        ],
    }
    return json.dumps(document, indent=2, ensure_ascii=False)


def _level(severity: Severity) -> str:
    if severity == Severity.HIGH:
        return "error"
    if severity == Severity.MEDIUM:
        return "warning"
    return "note"


def _artifact_uri(path) -> str:
    """Absolute file:// URI, even for a relative path. Never raises."""
    candidate = Path(path)
    for attempt in (candidate, Path.cwd() / candidate):
        try:
            return attempt.resolve().as_uri()
        except (OSError, ValueError):
            continue
    return "file:///" + str(candidate).replace("\\", "/").lstrip("/")
