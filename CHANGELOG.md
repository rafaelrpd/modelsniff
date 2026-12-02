# Changelog

All notable changes to this project are documented here.
Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Versioning: [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-12-02

### Added

- `modelvet audit`: format detection from magic bytes and structural
  verification for safetensors, GGUF, legacy ggml, PyTorch zip and pickle.
- End-of-data checks: appended bytes and embedded PE/ELF executables after the
  last tensor.
- GGUF `tokenizer.chat_template` scanning for command-like text.
- Pickle disassembly without execution, covering protocol 0–5, including
  `STACK_GLOBAL` (protocol 4+) and the Windows `nt system` spelling.
- `modelvet trust`: Hugging Face publisher reputation and SHA-256 verification
  against the published LFS object.
- Output as text, JSON and SARIF 2.1.0.
- Test suite with synthetic attack samples; no real payloads.
