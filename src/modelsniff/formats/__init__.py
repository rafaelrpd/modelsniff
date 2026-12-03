"""Format analyzers. Each exposes ``analyze(path, size) -> Result``."""

from . import ggml, gguf, onnx, safetensors, torchzip

__all__ = ["ggml", "gguf", "onnx", "safetensors", "torchzip"]
