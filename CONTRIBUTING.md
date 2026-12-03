# Contributing

Thanks for helping make model files safer.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest
ruff check src tests
```

## Ground rules

1. **Never execute untrusted input.** Analyzers may read bytes, parse headers and
   disassemble pickles. They must not unpickle, import, `eval`, or spawn anything
   found inside a file. PRs that break this are rejected regardless of purpose.
2. **Evidence over heuristics.** A finding needs a structural reason ("the tensor
   table ends at 0x1234 but the file is 0x2000 bytes long"), not a vibe.
3. **Say what you don't know.** If a format cannot prove its end, emit LOW
   `NOT_VERIFIED` rather than staying silent.
4. **Stable codes.** Finding codes are API. Adding one is fine; renaming one needs
   a changelog entry and a deprecation note.
5. **No new runtime dependencies.** The package must stay usable in an air-gapped
   environment with a stock Python.

## Adding a detector

```
src/modelsniff/formats/<format>.py   -> analyze(path, size) -> Result
src/modelsniff/detect.py             -> dispatch on magic bytes
tests/samples.py                   -> builder for clean + malicious samples
tests/test_<format>.py             -> at least one attack case
```

Samples are **synthetic bytes**. Do not commit real malware, real credentials, or
a working payload. A fake PE header that never runs is enough to test the
detector.

## Tests

```bash
pytest -q                 # full suite, no network
pytest -q -k safetensors  # one area
```

Network tests are not part of the suite: `modelsniff trust` is tested against
mocked API responses. If you add a live test, mark it `@pytest.mark.network` and
keep it opt-in.

## Pull requests

- One topic per PR.
- Keep the diff small and readable.
- Update `CHANGELOG.md` under `Unreleased`.
- CI must pass on Linux, Windows and macOS for Python 3.9–3.13.

## Reporting a false positive

Include the format, the file size, and the finding code. Do **not** attach a
malicious file; a minimal reproducer (or a description of the byte layout) is
enough.
