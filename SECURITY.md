# Security policy

## Scope

`modelsniff` reads and parses untrusted files. A vulnerability here is anything
that makes the tool **execute, import, or leak** data from a file it is
inspecting, or that makes it silently accept a malicious file.

In scope:

- code execution, import or unpickling triggered by a file
- parser crashes that hide a HIGH finding (denial of detection)
- path traversal or arbitrary file write via crafted input
- findings that can be spoofed into looking clean

Out of scope:

- the models themselves being bad (quality, bias, licence)
- a clean verdict for a format we explicitly mark `NOT_VERIFIED`
- anything requiring `--follow-links` on a hostile filesystem

## Reporting

Open a private security advisory on GitHub:
`Security` → `Advisories` → `Report a vulnerability`.

Please do not open a public issue for a bypass.

Include:

- affected version and OS
- the finding code you expected
- a minimal description of the byte layout, or a synthetic sample **without a
  working payload**

We aim to acknowledge within 72 hours.

## Design commitments

These are invariants; a PR that breaks one is rejected:

1. `pickle` files are disassembled with `pickletools`, never unpickled.
2. Nothing from a scanned file is imported, evaluated, or executed.
3. Analyzers open files read-only.
4. `modelsniff` makes network calls only from `modelsniff trust`, only to
   `huggingface.co`.
5. A parser failure is reported as a finding, never swallowed into a clean result.

## Supply chain of this project

- No runtime dependencies.
- CI runs the full suite on Linux, Windows and macOS.
- Releases are built from a tagged commit by GitHub Actions.
