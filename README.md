# modelsniff

[![ci](https://github.com/rafaelrpd/modelsniff/actions/workflows/ci.yml/badge.svg)](https://github.com/rafaelrpd/modelsniff/actions/workflows/ci.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](pyproject.toml)

**Sniff AI model files before you load them.**

`modelsniff` reads the bytes, not the filename. It answers three questions:

1. **Is this really the format it claims to be?** (safetensors, GGUF, ggml, ONNX, PyTorch zip, pickle)
2. **Is there anything appended after the model data?** — executables, scripts, padding
3. **Does loading it execute code?** — dangerous pickle globals, hidden instructions in a GGUF chat template

```console
$ modelsniff audit ./models
FORMAT                              SIZE  FILE
----------------------------------------------------------------------------
safetensors                       16.1GB  models/flux1-dev-fp8.safetensors
GGUF                             707.7MB  models/nemotron-3.5-Q8_0.gguf
ggml-legacy                      574.0MB  models/ggml-large-v3-turbo-q5_0.bin

3 file(s), 3 model(s), 17.4 GiB total

=== FINDINGS (0) ===
none.
```

## Why

Loaders trust the header. `llama.cpp` and Ollama stop reading at the last tensor,
so anything after it is invisible to them but still shipped in the file. In 2026
that was used in the wild: a GGUF carrying a ~11 MB Windows executable after the
last tensor, plus a `tokenizer.chat_template` that prompt-injects the agent into
unpacking and running it.

The same class of problem exists elsewhere:

| Format | How it hurts |
|---|---|
| `.pt` / `.pth` / `.ckpt` / `.pkl` | `torch.load` executes the pickle → arbitrary code |
| `.bin` (raw) | ambiguous container, often a pickle in disguise |
| any model | bytes appended after the data, ignored by the loader |
| GGUF | `chat_template` ships with the model and reaches the chat loop |
| ONNX | protobuf with no internal length check |

`modelsniff` checks all of these **without executing or importing anything**.

## Install

Python 3.9+. No runtime dependencies.

```bash
# from GitHub (primary method until the PyPI release)
pip install git+https://github.com/rafaelrpd/modelsniff.git

# from a checkout
pip install -e .
```

A PyPI release under the name `modelsniff` is coming.

## Quick start

```bash
# audit everything on the machine
modelsniff audit

# audit one directory or one file
modelsniff audit ./models
modelsniff audit ./models/flux1-dev-fp8.safetensors

# only the current folder, ignore small files
modelsniff audit --cwd --min-size 10M

# machine-readable
modelsniff audit ./models --format json
modelsniff audit ./models --format sarif -o modelsniff.sarif

# reputation of a Hugging Face repo, before downloading
modelsniff trust Qwen/Qwen3-ASR-0.6B

# after downloading: does the SHA-256 match what HF publishes?
modelsniff trust Qwen/Qwen3-ASR-1.7B --local ./model-00001-of-00002.safetensors

# quick hash
modelsniff hash ./model.safetensors
```

## Commands

### `modelsniff audit [paths...]`

| Flag | Meaning |
|---|---|
| `--cwd` | scan the current directory instead of all volumes |
| `--min-size SIZE` | ignore files smaller than `SIZE` (`100K`, `10M`, `1G`); default `100K` |
| `--exclude DIR` | skip a directory (repeatable) |
| `--follow-links` | follow symlinks (off by default) |
| `--max-scan SIZE` | scan at most `SIZE` per file; larger files get their first and last halves, and the skipped middle is reported as `SCAN_TRUNCATED` (default: whole file) |
| `--format text\|json\|sarif` | output format |
| `-o FILE` | write the report to a file |
| `--no-table` | print only findings |
| `-q` | no progress output |

Exit codes:

| code | meaning |
|---|---|
| `0` | nothing above LOW |
| `1` | at least one MEDIUM finding |
| `2` | at least one HIGH finding |
| `3` | a path argument did not exist (the other paths were still scanned) |

An **explicitly named file** is always analysed, whatever its extension or
`--min-size`. Directory walks use the extension list plus a cheap magic-byte
sniff (GGUF, ggml, pickle protocol header, HDF5, or a zip that contains a pickle
index).

### `modelsniff trust <author/repo> [--local FILE]`

Prints publisher tier, account/repo age, downloads, followers, licence, and
splits weight files into safe (`.safetensors`, `.gguf`, `.onnx`) and unsafe
(`.pt`, `.pth`, `.ckpt`, `.pkl`, `.bin`).

Score → verdict:

| score | verdict | exit |
|---|---|---|
| `0` | OK | 0 |
| `1–2` | CAUTION | 1 |
| `3–4` | HIGH CAUTION | 1 |
| `>=5` | AVOID | 2 |

Signals for **unknown publishers** (in neither allowlist):

| signal | points |
|---|---|
| account younger than 30 days | +3 |
| account younger than 180 days | +2 |
| fewer than 50 followers **and** fewer than 5 models | +2 |

Signals for **every publisher**:

| signal | points |
|---|---|
| repository younger than 7 days | +2 |
| repository younger than 30 days | +1 |
| fewer than 100 downloads | +2 |
| fewer than 1000 downloads | +1 |
| unsafe weight files present (`.pt`, `.pth`, `.ckpt`, `.pkl`, `.bin`, `.h5`) | +2 |
| weights exist but none in safetensors/gguf/onnx | +1 |

Age signals are mutually exclusive (the stricter one applies), and so are the
download signals. A publisher on the official allowlist is capped at `CAUTION`
unless it ships unsafe weight files. A `known-community` repacker skips the
account signals and gets everything else.

`--local` compares the file's SHA-256 against the `lfs.oid` published by
Hugging Face. A mismatch exits `2`.

Gated or private repositories return 401/403 and need `HF_TOKEN` after you
accept the licence on the site. A 404 means the repository does not exist.

## What each check proves

| Format | Verification |
|---|---|
| safetensors | header JSON parsed; every `data_offsets` in bounds; `8 + header + max(offset) == filesize` |
| GGUF | full KV + tensor table; `data_start + offset + size` for every tensor; end compared to file size; `tokenizer.chat_template` scanned |
| ggml legacy | hyper-parameters, mel filters, vocabulary, then every tensor walked until EOF |
| PyTorch zip | every pickle entry scanned (by name **and** first-bytes sniff, not just `data.pkl`); per-entry encryption/compression errors become findings; byte and entry budgets; zip trailer checked |
| pickle | `pickletools` disassembly + stack/memo emulation of `GLOBAL`/`STACK_GLOBAL`. Executed globals are tiered: dangerous callables → `PICKLE_RCE` (HIGH), CapWords checkpoint classes and named reconstructors → clean, known ML libraries → `PICKLE_THIRD_PARTY_GLOBAL` (LOW), unknown or lowercase names under a trusted prefix → `PICKLE_UNKNOWN_GLOBAL` (MEDIUM). Python 2 aliases are normalised; joblib's interleaved array bytes are skipped exactly. Heuristic, not a proof |
| ONNX | protobuf field walk; the message must end exactly at EOF |
| any | real PE (`MZ` + `e_lfanew` → `PE\0\0`) and ELF headers after the data |

Codes reported: `TRAILING_DATA`, `EMBEDDED_PE`, `EMBEDDED_ELF`,
`SUSPICIOUS_CHAT_TEMPLATE`, `PICKLE_RCE`, `PICKLE_UNKNOWN_GLOBAL`,
`PICKLE_UNREADABLE`, `PICKLE_TRUNCATED`, `PICKLE_SCAN_INCOMPLETE`,
`NO_PICKLE`, `TRUNCATED`, `TENSOR_OFFSET_OOB`, `INVALID_FORMAT`,
`ZIP_PREPENDED_DATA`, `SUSPICIOUS_METADATA`, `EMBEDDED_MACHO`,
`EMBEDDED_SCRIPT`, `SCAN_TRUNCATED`, `PICKLE_THIRD_PARTY_GLOBAL`, `UNREADABLE`,
and more.

## What it does not do

- **It does not tell you the model is good.** Clean bytes ≠ good weights.
- **It does not scan every format deeply.** HDF5, TFLite and NumPy get a
  recognition + tail scan only.
- **It is not an antivirus.** It looks for specific, structural evidence.
- **It does not execute anything.** No unpickling, no imports from the file.

## Use in CI

```yaml
# after the PyPI release this can become: pip install modelsniff
- run: pip install git+https://github.com/rafaelrpd/modelsniff.git
- run: modelsniff audit ./models --min-size 1M --format sarif -o modelsniff.sarif
- uses: github/codeql-action/upload-sarif@v3
  with:
    sarif_file: modelsniff.sarif
```

Any HIGH finding fails the job (`exit 2`).

## Adding a format

1. Create `src/modelsniff/formats/yourformat.py` exposing `analyze(path, size) -> Result`.
2. Add findings with a stable code and a `Severity`.
3. Return meaningful `result.meta` (tensor count, end offset, trailing bytes).
4. Register the magic bytes in `src/modelsniff/detect.py`.
5. Add a builder in `tests/samples.py` and at least one attack test.

The rule for every analyzer: **compute where the data ends and compare with the
file size**. If a format cannot do that, say so with a LOW `NOT_VERIFIED`
finding instead of pretending.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Security reports: [SECURITY.md](SECURITY.md).

## License

MIT.
