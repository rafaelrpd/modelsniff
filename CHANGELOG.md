# Changelog

All notable changes to this project are documented here.
Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Versioning: [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.1] - 2026-12-03

### Changed

- First GitHub and PyPI release under the name `modelsniff`; install with
  `pip install modelsniff`.
- Renamed the project from `modelvet` to `modelsniff`: the PyPI name `modelvet`
  was already taken by another project. The repository now lives at
  https://github.com/rafaelrpd/modelsniff and the command is `modelsniff`.

### Fixed

- Pickle scanning emulates the pickle stack and memo, so `STACK_GLOBAL`
  resolves the module and name actually used instead of the last two strings
  pushed. A `MEMOIZE` + `POP` sequence no longer hides `os.system`.
- Pickle classification uses an allowlist of checkpoint globals instead of a
  denylist. Executed globals outside it are `PICKLE_RCE` (HIGH) for modules that
  can run code, `PICKLE_UNKNOWN_GLOBAL` (MEDIUM) otherwise.
- `PICKLE_TRUNCATED` is reported when the per-pickle size or opcode cap is hit,
  instead of silently returning a partial result.
- PyTorch zip scanning covers every pickle entry, found by name or by a
  two-byte content sniff, instead of the first four `*.pkl` entries. Byte and
  entry budgets emit `PICKLE_SCAN_INCOMPLETE` when exceeded.
- Per-entry zip failures (encryption, unsupported compression, CRC) become
  `PICKLE_UNREADABLE` findings and no longer abort the scan.
- A single unreadable file no longer aborts an audit: it becomes an `UNREADABLE`
  (MEDIUM) finding and the remaining files are still scanned.
- A missing path argument reports `path not found` and exits `3`, while other
  paths are still scanned.
- An explicitly named file is always analysed, regardless of extension or
  `--min-size`. Directory walks additionally sniff unknown extensions for GGUF,
  ggml, pickle, HDF5 and zips containing a pickle index.
- SARIF uses an absolute `file://` URI for relative paths instead of raising
  `ValueError`.
- ONNX trailing bytes are counted from the last successfully parsed field, so
  the reported size is never negative; trailing data is `TRAILING_DATA` (MEDIUM)
  and an embedded executable after it is still HIGH.
- A malformed ONNX protobuf is reported as `INVALID_FORMAT` (HIGH) instead of
  being treated as readable.
- `modelsniff trust` reports HTTP 404 as "repository not found" and HTTP 401/403
  as "gated or private", instead of blaming the licence for a missing repo.
- Pickle classification is tiered instead of one blunt allowlist: dangerous
  callables (`load`, `read_pickle`, `system`, `eval`, ...) are HIGH even inside
  a trusted library; checkpoint libraries are clean; known ML libraries are
  LOW `PICKLE_THIRD_PARTY_GLOBAL`; unknown globals stay MEDIUM.
- Python 2 global names (`__builtin__.xrange`, `copy_reg._reconstructor`,
  `exceptions.OSError`) are normalised through a static copy of CPython's
  `pickle._compat_pickle` table.
- joblib files are parsed correctly: the alignment header and raw NumPy bytes
  interleaved in the pickle stream are skipped using the declared shape/dtype,
  and object arrays are scanned as nested pickles. Undeterminable segments are
  `PICKLE_UNREADABLE` (MEDIUM).
- The trusted prefix tier no longer auto-trusts every global. Only CapWords
  classes (minus a file/worker blocklist such as `NpzFile`, `HDFStore`,
  `Memory`, `Parallel`, `Popen`) and an explicit set of lowercase reconstructors
  are clean; `numpy.os`, `scipy.io.loadmat`, `scipy.io.savemat`,
  `sklearn.datasets.fetch_openml` and `sklearn.utils._testing.*` are reported.

### Added

- Whole-file streaming scan for embedded PE, ELF, Mach-O and shebang scripts in
  formats that are not deeply parsed (HDF5, TFLite, NumPy, SQLite, CoreML,
  unknown `.bin`/`.dat`). Chunks are 4 MiB with a 4 KiB overlap, so a header on
  a chunk boundary is still found. Mach-O validation rejects Java class files
  that share the `0xCAFEBABE` magic.
- `modelsniff audit --max-scan SIZE` bounds that scan; files above the limit have
  their first and last halves inspected and the skipped middle reported as
  `SCAN_TRUNCATED` (MEDIUM) instead of being silently ignored.
- Regression suite ported from the external adversarial harness, plus a
  deterministic 300-case mutation fuzz asserting the scan never aborts.

## [0.1.0] - 2026-12-02

### Added

- `modelsniff audit`: format detection from magic bytes and structural
  verification for safetensors, GGUF, legacy ggml, PyTorch zip and pickle.
- End-of-data checks: appended bytes and embedded PE/ELF executables after the
  last tensor.
- GGUF `tokenizer.chat_template` scanning for command-like text.
- Pickle disassembly without execution, covering protocol 0–5, including
  `STACK_GLOBAL` (protocol 4+) and the Windows `nt system` spelling.
- `modelsniff trust`: Hugging Face publisher reputation and SHA-256 verification
  against the published LFS object.
- Output as text, JSON and SARIF 2.1.0.
- Test suite with synthetic attack samples; no real payloads.
