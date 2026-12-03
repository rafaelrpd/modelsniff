# Threat model

What `modelvet` assumes, what it checks, and where it stops.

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
| 3 | Code execution via pickle (`.pt`, `.pth`, `.ckpt`, `.pkl`, `.bin`) | partially, heuristically | `pickletools` disassembly plus a stack/memo emulation that resolves the module and name each executing opcode really calls; an allowlist decides what a checkpoint is expected to use, everything else is reported |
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
- **Allowlist, not proof.** A small set of globals is considered normal for
  checkpoints: `collections.*`, `torch._utils._rebuild_*`, torch storages and
  dtypes, `torch.Size`/`device`, `numpy.*_reconstruct`/`ndarray`/`dtype`,
  `scipy.sparse.*`, `copyreg._reconstructor`, `_codecs.encode`, basic builtins.
  Those are trusted **by name**. If one of them had a dangerous overload the
  scanner would not notice.
- **Anything else is reported.** A global that is actually executed and is not
  allowlisted becomes `PICKLE_RCE` (HIGH) when its module can run commands or
  touch the system (`os`, `subprocess`, `builtins` minus allowlisted names,
  `ctypes`, `pathlib`, `tarfile`, `zipfile`, `operator`, `asyncio`, …) and
  `PICKLE_UNKNOWN_GLOBAL` (MEDIUM) otherwise. An unresolvable `STACK_GLOBAL` is
  treated as unknown, never as clean.
- **The emulation is best effort.** It tracks strings, integers, containers,
  the memo and globals. It is not a full pickle interpreter; a deliberately
  desynchronised stack can produce a false negative, and unusual legitimate
  pickles can produce a false positive.
- **Budgets.** 200 MB per pickle, 512 MiB and 100 000 entries per zip. Hitting
  a budget emits `PICKLE_TRUNCATED` or `PICKLE_SCAN_INCOMPLETE`; those are
  never reported as clean.
- **Data-only pickles are not judged.** A pickle that never executes a global
  (plain dicts, lists, numbers) cannot be classified as dangerous by this
  method, and is not.

## Trust boundary

`modelvet` treats the file as **data only**. The design invariant is that no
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
