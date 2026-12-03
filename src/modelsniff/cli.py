"""Command line interface."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Callable, List, Optional, Sequence

from . import __version__
from .core import Severity
from .report import render_audit, render_trust, to_json, to_sarif
from .scan import default_roots, scan, system_excludes
from .trust import check_repo, sha256_file, verify_local

__all__ = ["main", "build_parser", "parse_size"]

EXIT_OK = 0
EXIT_WARN = 1
EXIT_FAIL = 2
EXIT_USAGE = 3


def parse_size(text: str) -> int:
    value = text.strip().lower().replace("ib", "").replace("b", "")
    multiplier = 1
    if value.endswith("k"):
        multiplier, value = 1024, value[:-1]
    elif value.endswith("m"):
        multiplier, value = 1024 ** 2, value[:-1]
    elif value.endswith("g"):
        multiplier, value = 1024 ** 3, value[:-1]
    try:
        return int(float(value) * multiplier)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("invalid size: %r" % text) from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="modelsniff",
        description="Inspect AI model files before you load them.",
    )
    parser.add_argument("--version", action="version", version="modelsniff %s" % __version__)
    sub = parser.add_subparsers(dest="command")

    audit = sub.add_parser(
        "audit",
        help="check local model files for appended payloads and unsafe pickles",
        description="Detect the real format from content and verify structure.",
    )
    audit.add_argument("paths", nargs="*", help="files or directories (default: all volumes)")
    audit.add_argument("--cwd", action="store_true", help="scan the current directory only")
    audit.add_argument(
        "--min-size",
        type=parse_size,
        default=parse_size("100K"),
        metavar="SIZE",
        help="ignore files smaller than SIZE (default 100K)",
    )
    audit.add_argument(
        "--exclude", action="append", default=[], metavar="DIR", help="skip DIR (repeatable)"
    )
    audit.add_argument("--follow-links", action="store_true", help="follow symbolic links")
    audit.add_argument(
        "--max-scan",
        type=parse_size,
        default=None,
        metavar="SIZE",
        help="scan at most SIZE of each file; larger files get their first and "
        "last halves (default: whole file)",
    )
    audit.add_argument(
        "--format", choices=["text", "json", "sarif"], default="text", help="output format"
    )
    audit.add_argument("-o", "--output", help="write the report to a file")
    audit.add_argument("--no-table", action="store_true", help="only print findings")
    audit.add_argument("-q", "--quiet", action="store_true", help="no progress output")

    trust = sub.add_parser(
        "trust",
        help="reputation of a Hugging Face repository, before downloading",
        description="Publisher, age, download counts, weight formats and local hash check.",
    )
    trust.add_argument("repo", help='"author/repo" or a huggingface.co URL')
    trust.add_argument("--local", help="file on disk to compare against the published SHA-256")
    trust.add_argument("--json", action="store_true", help="machine-readable output")
    trust.add_argument("--timeout", type=int, default=20, help="HTTP timeout in seconds")

    hash_cmd = sub.add_parser("hash", help="print the SHA-256 of a file")
    hash_cmd.add_argument("file")

    return parser


def _audit(args, out) -> int:
    paths: Sequence[str]
    if args.cwd:
        paths = ["."]
    elif args.paths:
        paths = args.paths
    else:
        paths = default_roots()

    excludes = system_excludes() | {os.path.abspath(p) for p in args.exclude}

    progress: Optional[Callable[[Path], None]] = None
    if not args.quiet and args.format == "text" and sys.stderr.isatty():

        def _progress(_path: Path) -> None:
            sys.stderr.write(".")
            sys.stderr.flush()

        progress = _progress

    missing = []

    def on_missing(raw: str) -> None:
        missing.append(raw)
        sys.stderr.write("path not found: %s\n" % raw)

    results = list(
        scan(
            paths,
            min_size=args.min_size,
            excludes=excludes,
            follow_links=args.follow_links,
            on_progress=progress,
            on_missing=on_missing,
            max_scan_bytes=args.max_scan,
        )
    )
    if progress is not None:
        sys.stderr.write("\n")

    if args.format == "json":
        out.write(to_json(results) + "\n")
    elif args.format == "sarif":
        out.write(to_sarif(results) + "\n")
    else:
        render_audit(results, out, table=not args.no_table)

    if missing:
        return EXIT_USAGE

    worst = max((r.severity for r in results), default=Severity.NONE)
    if worst == Severity.HIGH:
        return EXIT_FAIL
    if worst == Severity.MEDIUM:
        return EXIT_WARN
    return EXIT_OK


def _trust(args, out) -> int:
    try:
        report = check_repo(args.repo, timeout=args.timeout)
    except PermissionError as exc:
        out.write("%s\n" % exc)
        return EXIT_FAIL
    except (LookupError, ConnectionError, ValueError) as exc:
        out.write("%s\n" % exc)
        return EXIT_FAIL

    if args.json:
        import json

        payload = report.to_dict()
        if args.local:
            entry, expected, actual, matches = verify_local(report, args.local)
            payload["local"] = {
                "file": args.local,
                "entry": entry,
                "expected_sha256": expected,
                "actual_sha256": actual,
                "matches": matches,
            }
        out.write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
        return _trust_exit(report, args.local)

    render_trust(report, out)

    if args.local:
        out.write("\nverifying %s ...\n" % args.local)
        entry, expected, actual, matches = verify_local(report, args.local)
        if not entry:
            out.write("  no matching file in the repository; hash NOT verified\n")
            return max(report.exit_code, EXIT_WARN)
        out.write("  sha256 local ..... %s\n" % actual)
        out.write("  sha256 published . %s\n" % expected)
        if matches:
            out.write("  result ........... MATCH (%s)\n" % entry)
        else:
            out.write("  result ........... MISMATCH (%s) -> do not use\n" % entry)
            return EXIT_FAIL
    return report.exit_code


def _trust_exit(report, local: Optional[str]) -> int:
    if local:
        entry, _expected, _actual, matches = verify_local(report, local)
        if entry and not matches:
            return EXIT_FAIL
        if not entry:
            return max(report.exit_code, EXIT_WARN)
    return report.exit_code


def main(argv: Optional[List[str]] = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:  # pragma: no cover - non-standard streams
                pass

    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        return EXIT_OK

    output = open(args.output, "w", encoding="utf-8") if getattr(args, "output", None) else sys.stdout
    try:
        if args.command == "audit":
            return _audit(args, output)
        if args.command == "trust":
            return _trust(args, output)
        if args.command == "hash":
            output.write(sha256_file(args.file) + "\n")
            return EXIT_OK
    finally:
        if output is not sys.stdout:
            output.close()
    return EXIT_FAIL


if __name__ == "__main__":
    sys.exit(main())
