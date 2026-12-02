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
| 3 | Code execution via pickle (`.pt`, `.pth`, `.ckpt`, `.pkl`, `.bin`) | yes | `pickletools` disassembly; `GLOBAL`/`STACK_GLOBAL` + `REDUCE`/`BUILD`/`NEWOBJ` into `os`, `subprocess`, `builtins`, `_io`, … |
| 4 | Polyglot zip / torch archive | yes | prepended bytes, EOCD position, trailing bytes, PE scan after the trailer |
| 5 | Bytes appended to an ONNX protobuf | yes | top-level protobuf walk must end exactly at EOF |
| 6 | Malicious repository that looks official | partially | publisher allowlist, account/repo age, downloads, weight formats |
| 7 | Tampered download from a trusted repository | yes, with `--local` | SHA-256 compared with the published LFS object |
| 8 | Dependency confusion in the *model's* code (`trust_remote_code=True`) | **no** | out of scope: that is arbitrary Python, not a model format |
| 9 | Malicious `config.json` / `.py` shipped in the repo | **no** | out of scope, except text patterns inside GGUF metadata |
| 10 | Backdoored weights that behave badly without a payload | **no** | cannot be detected structurally |
| 11 | Filesystem tricks (symlinks, junctions) to read other files | partially | symlinks not followed by default |
| 12 | Zip bomb / decompression bomb | partially | pickle entries capped at 200 MB, KV/array counts capped |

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
