# Threat model

What `modelsniff` assumes, what it checks, and where it stops.

## Adversary

Someone who can hand you a model file or a repository link. They control every
byte of the file, the metadata, the chat template, the file name and the
repository name. They do **not** control your local Python, your filesystem
permissions, or the network between you and `huggingface.co`.

## Assets

1. Code execution on the machine that loads the model.
2. Credentials and browser data accessible from that machine.
3. Integrity of what you think you downloaded (provenance).

## Attack paths and coverage

| # | Path | Covered | How |
|---|---|---|---|
| 1 | Executable appended after the last tensor (GGUF / ggml / safetensors) | yes | data end computed from the tensor table, compared with file size; PE/ELF validated by header |
| 2 | Hidden instructions in `tokenizer.chat_template` | yes, heuristically | regex over command-like text (`curl`, `powershell`, `base64 -d`, `os.system`, `/dev/tcp`, …) |
| 3 | Code execution via pickle (`.pt`, `.pth`, `.ckpt`, `.pkl`, `.bin`) | partially, heuristically | `pickletools` disassembly plus a stack/memo emulation that resolves the module and name each executing opcode really calls; a tiered classifier decides whether the global is dangerous, expected from a checkpoint library, known third-party ML code, or unknown |
| 4 | Polyglot zip / torch archive | yes | every entry scanned by name and by content sniff, prepended bytes, EOCD position, trailing bytes, PE scan after the trailer |
| 5 | Bytes appended to an ONNX protobuf | yes | top-level protobuf walk must end exactly at EOF |
| 6 | Malicious repository that looks official | partially | publisher allowlist, account/repo age, downloads, weight formats |
| 7 | Tampered download from a trusted repository | yes, with `--local` | SHA-256 compared with the published LFS object |
| 8 | Dependency confusion in the *model's* code (`trust_remote_code=True`) | **no** | out of scope: that is arbitrary Python, not a model format |
| 9 | Malicious `config.json` / `.py` shipped in the repo | **no** | out of scope, except text patterns inside GGUF metadata |
| 10 | Backdoored weights that behave badly without a payload | **no** | cannot be detected structurally |
| 11 | Filesystem tricks (symlinks, junctions) to read other files | partially | symlinks not followed by default |
| 12 | Zip bomb / decompression bomb | partially | pickle entries capped at 200 MB, KV/array counts capped |

## Pickle detection is heuristic

Item 3 is the one place where the answer depends on judgement, not on a length
field. Be explicit about what that means:

- **Static only.** The file is disassembled with `pickletools`; nothing is
  unpickled, imported or called. A payload that only misbehaves at load time
  inside a library is invisible here.
- **Four tiers, checked in order.** *Dangerous* wins even inside a trusted
  library: `os`, `subprocess`, `ctypes`-style modules plus a callable blocklist
  (`load`, `read_*`, `save*`, `fetch_*`, `system`, `eval`, `getattr`, `open`,
  `memmap`, ...). *Trusted* is deliberately narrow: CapWords classes from
  numpy/scipy/pandas/sklearn/joblib/torch, minus a blocklist of file and worker
  classes (`NpzFile`, `HDFStore`, `ExcelWriter`, `Memory`, `Parallel`, `Popen`,
  `Pool`, ...), plus an explicit set of lowercase reconstructors
  (`_reconstruct`, `_frombuffer`, `_mareconstruct`, `_unpickle*`,
  `__pyx_unpickle_*`, `_rebuild*`, `_new_*Index`, `new_block`, ...). Every other
  lowercase name under a trusted prefix is MEDIUM: `numpy.os` is an attribute
  re-export that pickle resolves with `getattr()`. Modules with an `io`/`npyio`
  segment are MEDIUM unless the callable reads or writes. *Third party* is known
  ML code outside that set (numba, xgboost, lightgbm, transformers, PIL, ...),
  reported as LOW `PICKLE_THIRD_PARTY_GLOBAL`. *Unknown* is everything else,
  MEDIUM `PICKLE_UNKNOWN_GLOBAL`.
- **Trust is by module prefix.** `numpy._core.numeric._frombuffer` and
  `numpy.core.numeric._frombuffer` are the same thing across numpy versions, so
  matching is on the prefix, not an exact list. The blocklist is checked first,
  so `numpy.load` is still HIGH.
- **Python 2 aliases are normalised.** Protocol 0-2 pickles store
  `__builtin__.xrange`, `copy_reg._reconstructor` or `exceptions.OSError`. A
  static copy of CPython's `pickle._compat_pickle` maps them before
  classification; nothing is imported from the scanned file.
- **joblib's interleaved arrays are skipped exactly.** joblib writes a one-byte
  padding length, that many `0xFF` bytes, then `shape * dtype.itemsize` raw
  bytes inside the pickle stream. The VM derives the length from the declared
  shape/dtype and alignment, skips it, and keeps scanning. Object arrays are
  written as a nested pickle, which is scanned recursively. If the length cannot
  be determined or exceeds the file, the result is `PICKLE_UNREADABLE` (MEDIUM),
  never clean.
- **Budgets.** 200 MB per pickle (256 MB after decompression for compressed
  joblib payloads). Hitting a budget emits `PICKLE_TRUNCATED`; it is never
  reported as clean.
- **Residual risk.** The emulation is best effort and is not a full pickle
  interpreter. A deliberately desynchronised stack can produce a false negative;
  unusual legitimate pickles can produce a false positive. Trusted callables are
  trusted by name, not audited.

## Trust boundary

`modelsniff` treats the file as **data only**. The design invariant is that no
analyzer path reaches `pickle.load`, `exec`, `eval`, `importlib`, or a subprocess
with attacker-controlled input. Tests assert that a pickled `open()` payload is
reported without the target file being created.

## Non-goals

- Proving a model is benign. Structural cleanliness is necessary, not sufficient.
- Sandboxing a loader you already ran.
- Replacing an antivirus, EDR, or network egress control.
- Verifying formats we cannot bound: HDF5, TFLite, NumPy, CoreML are recognised
  and tail-scanned, and reported as `NOT_VERIFIED`.

## Residual risk

A file can pass every check here and still be malicious in ways that only appear
at inference time (prompt injection baked into weights, trojaned behaviour) or
through code you load separately (`trust_remote_code`). The tool narrows the
attack surface; it does not certify the artifact.
