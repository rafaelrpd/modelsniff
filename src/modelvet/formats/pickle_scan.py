"""Pickle inspection without deserialising.

``torch.load`` on an untrusted ``.pt``/``.pth``/``.ckpt`` runs whatever the
pickle says. We disassemble the opcodes with :mod:`pickletools` and emulate
just enough of the pickle virtual machine (stack, memo, small containers) to
know *which* global each executing opcode really calls.

The emulation never imports, resolves or calls anything. When a
``STACK_GLOBAL`` cannot be resolved it is treated as unknown, never as clean.

Classification is tiered:

* **dangerous** (HIGH ``PICKLE_RCE``) - checked first and always wins, even
  inside a trusted library: os/subprocess/ctypes-style modules, and a callable
  blocklist (``load``, ``read_pickle``, ``system``, ``eval``, ``getattr``, ...).
* **trusted** (no finding, recorded in ``meta``) - the ecosystem a checkpoint
  legitimately comes from: numpy, scipy, pandas, sklearn, joblib's array
  wrapper, torch tensor rebuild helpers, collections, copyreg, ...
* **third party** (LOW ``PICKLE_THIRD_PARTY_GLOBAL``, exit 0) - known ML
  libraries beyond that set: numba, xgboost, lightgbm, PIL, transformers, ...
* **unknown** (MEDIUM ``PICKLE_UNKNOWN_GLOBAL``) - everything else executed.

Python 2 spellings are normalised through a static copy of CPython's
``pickle._compat_pickle`` tables (``__builtin__.xrange`` -> ``builtins.range``).

joblib writes raw NumPy array bytes *inside* the pickle stream after building a
``NumpyArrayWrapper``. The VM derives the exact segment length from the declared
shape and dtype and skips it, then keeps scanning. A fake wrapper can only skip
bytes it declares; whatever follows is still disassembled.
"""

from __future__ import annotations

import io
import pickletools
import re
import zlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from .. import compat_pickle

__all__ = [
    "PickleScan",
    "scan_bytes",
    "suspicious_text",
    "MAX_PICKLE_BYTES",
    "ALLOWED_GLOBALS",
    "HIGH_RISK_MODULES",
    "HIGH_RISK_PREFIXES",
    "TRUSTED_PREFIXES",
    "THIRD_PARTY_PREFIXES",
    "DANGEROUS_NAMES",
    "is_allowed",
]

MAX_PICKLE_BYTES = 200 * 1024 * 1024
MAX_DECOMPRESSED_BYTES = 256 * 1024 * 1024
_MAX_OPS = 4_000_000
_MAX_ITEMS = 10_000

EXECUTING_OPS = {"REDUCE", "BUILD", "INST", "OBJ", "NEWOBJ", "NEWOBJ_EX"}

# ---------------------------------------------------------------- tables

_TORCH_DTYPES = (
    "float16", "float32", "float64", "bfloat16", "int8", "int16", "int32",
    "int64", "uint8", "bool", "complex64", "complex128", "qint8", "quint8",
    "qint32", "quint4x2", "quint2x4", "float8_e4m3fn", "float8_e5m2",
)

_TORCH_STORAGES = (
    "FloatStorage", "DoubleStorage", "HalfStorage", "BFloat16Storage",
    "LongStorage", "IntStorage", "ShortStorage", "CharStorage", "ByteStorage",
    "BoolStorage", "UntypedStorage", "TypedStorage",
)

# Exact globals that are normal in checkpoints. Prefix tiers below cover the
# rest; this set exists for names that would otherwise fall through a gap.
ALLOWED_GLOBALS: Set[str] = {
    "builtins.set", "builtins.frozenset", "builtins.slice", "builtins.complex",
    "builtins.bytearray", "builtins.object", "builtins.dict", "builtins.list",
    "builtins.tuple", "builtins.int", "builtins.float", "builtins.str",
    "builtins.bytes", "builtins.bool", "builtins.range",
    "builtins.Ellipsis", "builtins.NotImplemented",
    "copyreg._reconstructor", "copy_reg._reconstructor",
    "_codecs.encode",
    "collections.OrderedDict", "collections.defaultdict", "collections.Counter",
    "collections.deque",
    "datetime.datetime", "datetime.date", "datetime.time", "datetime.timedelta",
    "datetime.timezone", "decimal.Decimal", "fractions.Fraction", "uuid.UUID",
    "numpy.core.multiarray._reconstruct", "numpy._core.multiarray._reconstruct",
    "numpy.core.multiarray.scalar", "numpy._core.multiarray.scalar",
    "numpy.ndarray", "numpy.dtype",
    "numpy.random._pickle.__randomstate_ctor",
    "numpy.random._pickle._bit_generator_ctor",
    "scipy.sparse._csc.csc_matrix", "scipy.sparse._csr.csr_matrix",
    "scipy.sparse._coo.coo_matrix", "scipy.sparse._lil.lil_matrix",
    "scipy.sparse._dok.dok_matrix", "scipy.sparse._bsr.bsr_matrix",
    "scipy.sparse.csc_matrix", "scipy.sparse.csr_matrix",
    "scipy.sparse.coo_matrix", "scipy.sparse.lil_matrix",
    "scipy.sparse.dok_matrix", "scipy.sparse.bsr_matrix",
    "scipy.sparse._compressed._cs_matrix", "scipy.sparse._data._data_matrix",
    "scipy.sparse._base.spmatrix",
    "torch.Size", "torch.device", "torch.layout", "torch.memory_format",
    "torch.strided", "torch.sparse_coo", "torch.per_tensor_affine",
    "torch.per_channel_affine",
    "torch._utils._rebuild_tensor",
    "torch._utils._rebuild_tensor_v2",
    "torch._utils._rebuild_parameter",
    "torch._utils._rebuild_parameter_with_state",
    "torch._utils._rebuild_sparse_tensor",
    "torch._utils._rebuild_device_tensor_from_numpy",
    "torch._utils._rebuild_from_type_v2",
    "torch._utils._rebuild_qtensor",
    "torch._utils._rebuild_wrapper_subclass",
    "torch._utils._rebuild_meta_tensor_no_storage",
    "torch.storage._load_from_bytes",
    "torch.serialization._get_layout",
}

ALLOWED_GLOBALS.update("torch." + name for name in _TORCH_DTYPES)
ALLOWED_GLOBALS.update("torch." + name for name in _TORCH_STORAGES)
ALLOWED_GLOBALS.update("torch.storage." + name for name in _TORCH_STORAGES)

# Modules that can execute code, touch the network or write files.
HIGH_RISK_MODULES: Set[str] = {
    "os", "posix", "nt", "ntpath", "subprocess", "socket", "pty", "sys",
    "ctypes", "importlib", "runpy", "shutil", "platform", "webbrowser",
    "requests", "urllib", "urllib2", "http", "pickle", "cPickle", "marshal",
    "code", "codeop", "commands", "popen2", "distutils", "setuptools",
    "io", "_io", "codecs", "builtins", "__builtin__",
    "timeit", "bdb", "cProfile", "profile", "trace", "lib2to3", "operator",
    "asyncio", "multiprocessing", "tarfile", "zipfile", "shelve", "glob",
    "pathlib", "site", "sysconfig",
}

HIGH_RISK_PREFIXES = (
    "numpy.testing",
    "torch.utils.bottleneck",
    "torch.utils.cpp_extension",
)

# Callables that are dangerous regardless of the module they come from: a
# trusted library can still expose a file reader or an evaluator.
DANGEROUS_NAMES: Set[str] = {
    "load", "loads", "load_npz", "read_pickle", "read_csv", "to_pickle",
    "to_csv", "eval", "exec", "query", "system", "popen", "run", "Popen",
    "call", "check_output", "check_call", "runstring", "compile", "open",
    "fromfile", "loadtxt", "genfromtxt", "savez", "save", "hub", "urlopen",
    "urlretrieve", "import_module", "__import__", "getattr", "setattr",
    "globals", "locals", "vars",
}

# Prefix matches for the same blocklist (read_csv, loadmat, savemat, fetch_*).
DANGEROUS_NAME_PREFIXES = (
    "read_", "load", "save", "write", "to_", "spawn", "download", "urlopen",
    "fetch_", "assert_run", "run_", "exec_", "f2py",
)

# Names that are suspicious but not proof of execution (memory-mapped writes).
MEDIUM_NAMES = {"memmap"}

# Path components that mark a module as unsafe on their own.
DANGEROUS_COMPONENTS = {
    "testing", "_testing", "tests", "test_utils", "_private", "f2py",
    "distutils", "ctypeslib", "hub", "bottleneck", "subprocess", "os",
    "externals", "_distributor_init",
}

# Path components that mean "file I/O" when they appear under a trusted
# package. Classes there are only MEDIUM unless the callable also looks like a
# reader/writer (those are caught by DANGEROUS_NAME_PREFIXES first).
IO_COMPONENTS = {"io", "npyio"}

# Classes that reach the filesystem, spawn workers or write caches. Even under
# a trusted package these are not safe to construct from an untrusted file.
TRUSTED_CLASS_BLOCKLIST = {
    "NpzFile", "memmap", "DataSource", "HDFStore", "ExcelWriter", "ExcelFile",
    "TextFileReader", "FileIO", "TemporaryDirectory", "TempMemmap", "Popen",
    "Pool", "Process", "Thread", "Timer", "Parallel", "Memory", "ThreadPool",
}

TRUSTED_CLASS_BLOCKLIST_PREFIXES = ("SGE",)

# Lowercase or underscore-prefixed reconstructors that legitimate checkpoints
# use. Everything else lowercase under a trusted prefix is T-C (MEDIUM): a
# lowercase name there is usually an attribute re-export (`numpy.os`) and
# pickle will happily getattr() it.
BENIGN_CALLABLES = {
    "_frombuffer", "_reconstruct", "_mareconstruct", "scalar", "dtype",
    "_new_Index", "__bit_generator_ctor", "__generator_ctor",
    "__randomstate_ctor", "_reconstructor", "_type_reconstructor",
    "_get_dtype", "_unpickle_block", "new_block", "make_block",
    "_new_DatetimeIndex", "_new_PeriodIndex", "_nan_object_to_array",
}

BENIGN_CALLABLE_PREFIXES = ("_unpickle", "__pyx_unpickle", "_rebuild", "_new_")

# Builtins that are pure data constructors. Everything else under builtins is
# treated as HIGH (map, breakpoint, getattr, eval, open, ...).
BUILTINS_SAFE = {
    "set", "frozenset", "slice", "complex", "bytearray", "bytes", "range",
    "object", "int", "float", "str", "list", "dict", "tuple", "bool", "chr",
    "NoneType", "Ellipsis", "NotImplemented",
}

# Every Python 2 exception that CPython maps to a builtins class is harmless
# data; include them so protocol-2 pickles of exceptions stay clean.
BUILTINS_SAFE.update(
    target.split(".", 1)[1]
    for source, target in compat_pickle.NAME_MAPPING.items()
    if source.startswith("exceptions.") and target.startswith("builtins.")
)

# T-A: where legitimate checkpoints come from. Matched by module prefix.
TRUSTED_PREFIXES = (
    "numpy.", "scipy.", "pandas.", "sklearn.", "joblib.",
    "collections.", "datetime.", "decimal.", "fractions.", "copyreg.",
    "copy_reg.", "_codecs.", "torch.",
)

# T-B: known ML ecosystem beyond the checkpoint core -> LOW, exit 0.
THIRD_PARTY_PREFIXES = (
    "numba.", "xgboost.", "lightgbm.", "catboost.", "statsmodels.",
    "networkx.", "PIL.", "torchvision.", "torchaudio.", "transformers.",
    "tokenizers.", "safetensors.", "onnx.", "onnxruntime.", "tensorflow.",
    "keras.", "gensim.", "spacy.", "nltk.", "lasagne.", "theano.", "mxnet.",
    "jax.", "flax.", "optax.", "cv2.", "imageio.", "librosa.", "soundfile.",
    "skimage.", "pywt.", "h5py.", "zarr.", "pyarrow.", "polars.", "dask.",
    "xarray.",
)

_SUSPICIOUS = [
    ("powershell", re.compile(r"\b(powershell|pwsh)\b", re.I)),
    ("cmd.exe", re.compile(r"\bcmd(\.exe)?\s*/c\b", re.I)),
    ("curl/wget", re.compile(r"\b(curl|wget|invoke-webrequest|iwr)\b", re.I)),
    ("shell pipe", re.compile(r"\|\s*(bash|sh|zsh|python3?)\b", re.I)),
    ("base64 decode", re.compile(r"(base64\s*-(d|decode)|frombase64string)", re.I)),
    ("os.system", re.compile(r"\bos\.system\b|\bos\.popen\b", re.I)),
    ("subprocess", re.compile(r"\bsubprocess\.(run|popen|call|check_output)\b", re.I)),
    ("reverse shell", re.compile(r"/dev/tcp/|\bnc\s+-e\b", re.I)),
    ("eval/exec", re.compile(r"\b(eval|exec)\s*\(", re.I)),
    ("lolbin", re.compile(r"\b(mshta|regsvr32|rundll32|certutil|bitsadmin|schtasks)\b", re.I)),
    ("temp path", re.compile(r"%temp%|appdata\\local\\temp|/tmp/", re.I)),
    ("tor", re.compile(r"\btor\.exe\b|\.onion\b", re.I)),
    ("miner", re.compile(r"\b(xmrig|stratum\+tcp|minerd)\b", re.I)),
    ("chmod +x", re.compile(r"chmod\s+\+x", re.I)),
]


def suspicious_text(text: str) -> Set[str]:
    """Return the labels of any command-like patterns found in ``text``."""
    return {label for label, rx in _SUSPICIOUS if rx.search(text)}


def is_allowed(qualname: str) -> bool:
    """True when a global is trusted for model checkpoints (T-A)."""
    tier, _ = classify(qualname)
    return tier == "trusted"


# ---------------------------------------------------------------- scan model


@dataclass
class PickleScan:
    globals: List[str] = field(default_factory=list)   # every global referenced
    executed: List[str] = field(default_factory=list)  # globals actually called
    ops: List[str] = field(default_factory=list)
    dangerous: List[str] = field(default_factory=list)  # HIGH
    unknown: List[str] = field(default_factory=list)    # MEDIUM
    third_party: List[str] = field(default_factory=list)  # LOW
    trusted: List[str] = field(default_factory=list)      # no finding
    skipped_segments: List[Tuple[int, int]] = field(default_factory=list)
    truncated: bool = False
    error: str = ""

    @property
    def ok(self) -> bool:
        return not (self.dangerous or self.unknown or self.error or self.truncated)


class _Unknown:
    """A stack value we could not resolve to a concrete object."""

    __slots__ = ("qualname",)

    def __init__(self, qualname: str = "<unresolved>") -> None:
        self.qualname = qualname

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return "_Unknown(%r)" % self.qualname


class _UnresolvedGlobal(_Unknown):
    """A GLOBAL/STACK_GLOBAL we could not resolve to module + name."""

    __slots__ = ()


class _Global:
    __slots__ = ("module", "name")

    def __init__(self, module: str, name: str) -> None:
        self.module = module
        self.name = name

    @property
    def qualname(self) -> str:
        return "%s.%s" % (self.module, self.name) if self.module else self.name


class _Dtype:
    __slots__ = ("name", "itemsize")

    def __init__(self, name: str, itemsize: Optional[int]) -> None:
        self.name = name
        self.itemsize = itemsize


class _ArrayWrapper:
    """Marker for ``joblib.numpy_pickle.NumpyArrayWrapper``."""

    __slots__ = ("nbytes",)

    def __init__(self) -> None:
        self.nbytes: Optional[int] = None


_MARK = object()

_DTYPE_ITEMSIZE = {
    "b1": 1, "?": 1, "i1": 1, "u1": 1, "i2": 2, "u2": 2, "f2": 2,
    "i4": 4, "u4": 4, "f4": 4, "i8": 8, "u8": 8, "f8": 8, "c8": 8,
    "O": 8, "M8": 8, "m8": 8, "f16": 16, "c16": 16, "c32": 32,
    "bool": 1, "int8": 1, "uint8": 1, "int16": 2, "uint16": 2,
    "int32": 4, "uint32": 4, "int64": 8, "uint64": 8, "float16": 2,
    "float32": 4, "float64": 8, "complex64": 8, "complex128": 16,
    "object": 8,
}

_BUILTIN_DTYPES = {
    "float": "f8", "int": "i8", "bool": "b1", "complex": "c16",
    "bytes": "S0", "str": "U0", "object": "O",
}


def dtype_itemsize(name: str) -> Optional[int]:
    """Itemsize for a NumPy dtype string like ``'<f8'``, ``'V64'`` or ``'int64'``."""
    cleaned = name.strip()
    while cleaned[:1] in ("<", ">", "=", "|", "!"):
        cleaned = cleaned[1:]
    if cleaned.startswith("U") or cleaned.startswith("S") or cleaned.startswith("V"):
        digits = cleaned[1:]
        if not digits.isdigit():
            return None
        width = int(digits)
        if cleaned.startswith("U"):
            return width * 4
        return width
    if cleaned.startswith("O"):
        return 8
    return _DTYPE_ITEMSIZE.get(cleaned)


def _split(qualname: str) -> Tuple[str, str]:
    module, _, name = qualname.rpartition(".")
    return module, name


def classify(qualname: str) -> Tuple[str, str]:
    """Return ``(tier, normalised_qualname)`` for an executed global."""
    normalised = compat_pickle.normalize(qualname)
    module, name = _split(normalised)
    top = module.split(".")[0] if module else ""
    components = module.split(".") if module else []

    # T-D: dangerous callable, always wins.
    if name in DANGEROUS_NAMES or name.startswith(DANGEROUS_NAME_PREFIXES):
        return "dangerous", normalised
    if name in MEDIUM_NAMES:
        return "unknown", normalised

    # T-D: dangerous module path.
    if top in HIGH_RISK_MODULES or module in HIGH_RISK_MODULES:
        if top in ("builtins", "__builtin__"):
            return ("trusted" if name in BUILTINS_SAFE else "dangerous"), normalised
        return "dangerous", normalised
    if any(component in DANGEROUS_COMPONENTS for component in components):
        return "dangerous", normalised
    if any(module == prefix or module.startswith(prefix + ".") for prefix in HIGH_RISK_PREFIXES):
        return "dangerous", normalised

    if normalised in ALLOWED_GLOBALS:
        return "trusted", normalised
    if top == "builtins":
        return ("trusted" if name in BUILTINS_SAFE else "dangerous"), normalised
    if any(module == prefix.rstrip(".") or module.startswith(prefix) for prefix in TRUSTED_PREFIXES):
        # T-A is deliberately narrow. A trusted package can still re-export a
        # dangerous module (`numpy.os`) or expose file/worker classes, and
        # pickle resolves those with plain getattr().
        if name in TRUSTED_CLASS_BLOCKLIST or name.startswith(TRUSTED_CLASS_BLOCKLIST_PREFIXES):
            return "dangerous", normalised
        if any(component in IO_COMPONENTS for component in components):
            return "unknown", normalised
        if name[:1].isupper():
            return "trusted", normalised
        if name in BENIGN_CALLABLES or name.startswith(BENIGN_CALLABLE_PREFIXES):
            return "trusted", normalised
        return "unknown", normalised
    if any(module == prefix.rstrip(".") or module.startswith(prefix) for prefix in THIRD_PARTY_PREFIXES):
        return "third_party", normalised
    return "unknown", normalised


# ---------------------------------------------------------------- joblib


def _decompress(data: bytes) -> Tuple[bytes, str]:
    """Inspect compressed joblib payloads (bounded). Returns (data, error)."""
    payload: Optional[bytes] = None
    if data[:2] == b"ZF":
        payload = data[2:]
    elif len(data) >= 2 and data[0] == 0x78 and data[1] in (0x01, 0x9C, 0xDA):
        payload = data
    if payload is None:
        return data, ""
    try:
        engine = zlib.decompressobj()
        output = engine.decompress(payload, MAX_DECOMPRESSED_BYTES + 1)
    except zlib.error as exc:
        return data, "compressed joblib could not be decompressed: %s" % exc
    if len(output) > MAX_DECOMPRESSED_BYTES:
        return data, "compressed joblib exceeds the decompression limit"
    return output, ""


def _is_object_dtype(dtype: Any) -> bool:
    if isinstance(dtype, _Dtype):
        return dtype.name.strip().lstrip("<>|=!").startswith("O")
    if isinstance(dtype, str):
        return dtype.strip().lstrip("<>|=!").startswith("O")
    if isinstance(dtype, _Global):
        return dtype.name == "object"
    return False


def _nested_pickle_end(reader: io.BytesIO) -> Optional[int]:
    """Consume a nested pickle stream and return the offset just past STOP."""
    try:
        for op, _arg, _pos in pickletools.genops(reader):
            if op.name == "STOP":
                return reader.tell()
    except Exception:  # noqa: BLE001 - malformed nested stream
        return None
    return None


def _array_nbytes(state: Any) -> Optional[int]:
    if not isinstance(state, dict):
        return None
    shape = state.get("shape")
    dtype = state.get("dtype")
    itemsize: Optional[int]
    if isinstance(dtype, _Dtype):
        if dtype.name.strip().lstrip("<>|=!") in ("O", "object"):
            return None  # object arrays are written as a nested pickle
        itemsize = dtype.itemsize
    elif isinstance(dtype, str):
        if dtype.strip().lstrip("<>|=!") in ("O", "object"):
            return None
        itemsize = dtype_itemsize(dtype)
    elif isinstance(dtype, _Global):
        if dtype.name == "object":
            return None
        mapped = _BUILTIN_DTYPES.get(dtype.name)
        itemsize = dtype_itemsize(mapped) if mapped else None
    else:
        itemsize = None
    if itemsize is None:
        return None
    if not isinstance(shape, (tuple, list)):
        return None
    if not shape:
        return itemsize
    total = 1
    for dimension in shape:
        if not isinstance(dimension, int) or dimension < 0:
            return None
        total *= dimension
    return total * itemsize


def _array_skip(state: Any, position: int) -> Optional[int]:
    """Total bytes to skip: alignment header (1 + padding) plus array bytes.

    joblib writes one byte holding the padding length, then that many ``0xFF``
    bytes, then the raw array, so the array itself starts on a 16-byte boundary
    relative to the file.
    """
    nbytes = _array_nbytes(state)
    if nbytes is None:
        return None
    alignment = state.get("numpy_array_alignment_bytes") if isinstance(state, dict) else None
    header = 0
    if isinstance(alignment, int) and alignment > 0:
        padding_length = alignment - ((position + 1) % alignment)
        header = 1 + padding_length
    return header + nbytes


# ---------------------------------------------------------------- VM


def scan_bytes(data: bytes, _depth: int = 0) -> PickleScan:
    """Disassemble and emulate a pickle stream, reporting executed globals."""
    result = PickleScan()
    if len(data) > MAX_PICKLE_BYTES:
        result.truncated = True
        data = data[:MAX_PICKLE_BYTES]

    data, decompression_error = _decompress(data)
    if decompression_error:
        result.error = decompression_error
        return result

    reader = io.BytesIO(data)
    size = len(data)
    stack: List[Any] = []
    memo: Dict[int, Any] = {}
    referenced: Set[str] = set()
    executed: List[str] = []

    def take(count: int) -> Optional[List[Any]]:
        if len(stack) < count:
            return None
        values = stack[-count:]
        del stack[-count:]
        return values

    def pop_to_mark() -> List[Any]:
        values: List[Any] = []
        while stack and stack[-1] is not _MARK:
            values.append(stack.pop())
        if stack and stack[-1] is _MARK:
            stack.pop()
        values.reverse()
        return values

    def note(value: Any) -> None:
        if isinstance(value, _Global):
            executed.append(value.qualname)
        elif isinstance(value, _UnresolvedGlobal):
            executed.append(value.qualname)

    def push_global(module: str, name: str) -> None:
        if module and name:
            global_value = _Global(module, name)
            referenced.add(global_value.qualname)
            stack.append(global_value)
        else:
            referenced.add("<unresolved>")
            stack.append(_UnresolvedGlobal())

    def flatten(items: List[Any]) -> List[Any]:
        return items if len(items) <= _MAX_ITEMS else [_Unknown()]

    try:
        for op, arg, _pos in pickletools.genops(reader):
            name = op.name
            result.ops.append(name)

            if name in ("PROTO", "FRAME", "READONLY_BUFFER"):
                continue
            if name == "MARK":
                stack.append(_MARK)
            elif name == "POP":
                take(1)
            elif name == "POP_MARK":
                pop_to_mark()
            elif name == "DUP":
                if stack:
                    stack.append(stack[-1])
            elif name == "MEMOIZE":
                if stack:
                    memo[len(memo)] = stack[-1]
            elif name in ("PUT", "BINPUT", "LONG_BINPUT"):
                if stack and isinstance(arg, int):
                    memo[arg] = stack[-1]
            elif name in ("GET", "BINGET", "LONG_BINGET"):
                if isinstance(arg, int):
                    stack.append(memo.get(arg, _Unknown()))
                else:
                    stack.append(_Unknown())
            elif name in (
                "SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE",
                "STRING", "BINSTRING", "SHORT_BINSTRING",
            ):
                stack.append(arg if isinstance(arg, str) else str(arg))
            elif name in ("INT", "BININT", "BININT1", "BININT2", "LONG", "LONG1", "LONG4"):
                stack.append(arg)
            elif name in ("FLOAT", "BINFLOAT"):
                stack.append(float(arg) if isinstance(arg, (int, float)) else _Unknown())
            elif name == "NONE":
                stack.append(None)
            elif name == "NEWTRUE":
                stack.append(True)
            elif name == "NEWFALSE":
                stack.append(False)
            elif name in ("BINBYTES", "SHORT_BINBYTES", "BINBYTES8", "BYTEARRAY8"):
                stack.append(bytes(arg) if isinstance(arg, (bytes, bytearray)) else _Unknown())
            elif name == "EMPTY_TUPLE":
                stack.append(())
            elif name == "EMPTY_LIST":
                stack.append([])
            elif name == "EMPTY_DICT":
                stack.append({})
            elif name == "EMPTY_SET":
                stack.append(set())
            elif name == "TUPLE":
                stack.append(tuple(flatten(pop_to_mark())))
            elif name in ("TUPLE1", "TUPLE2", "TUPLE3"):
                count = {"TUPLE1": 1, "TUPLE2": 2, "TUPLE3": 3}[name]
                values = take(count)
                stack.append(tuple(values) if values else _Unknown())
            elif name == "LIST":
                stack.append(list(flatten(pop_to_mark())))
            elif name == "DICT":
                stack.append(_dict_from(pop_to_mark()))
            elif name in ("SET", "FROZENSET"):
                values = flatten(pop_to_mark())
                try:
                    stack.append(set(values))
                except TypeError:
                    stack.append(_Unknown())
            elif name == "APPEND":
                values = take(1)
                if values and isinstance(stack[-1], list):
                    stack[-1].append(values[0])
            elif name == "APPENDS":
                values = pop_to_mark()
                if stack and isinstance(stack[-1], list):
                    stack[-1].extend(values)
            elif name == "SETITEM":
                values = take(2)
                if values and isinstance(stack[-1], dict):
                    _dict_set(stack[-1], values[0], values[1])
            elif name == "SETITEMS":
                values = pop_to_mark()
                if stack and isinstance(stack[-1], dict):
                    for index in range(0, len(values) - 1, 2):
                        _dict_set(stack[-1], values[index], values[index + 1])
            elif name == "ADDITEMS":
                values = pop_to_mark()
                if stack and isinstance(stack[-1], set):
                    try:
                        stack[-1].update(values)
                    except TypeError:
                        pass
            elif name == "GLOBAL":
                module, global_name = _split_global(arg)
                push_global(module, global_name)
            elif name == "STACK_GLOBAL":
                pair = take(2) or []
                if (
                    len(pair) == 2
                    and isinstance(pair[0], str)
                    and isinstance(pair[1], str)
                ):
                    push_global(pair[0], pair[1])
                else:
                    referenced.add("<unresolved>")
                    stack.append(_UnresolvedGlobal())
            elif name == "INST":
                pair = take(2) or []
                if len(pair) == 2 and all(isinstance(item, str) for item in pair):
                    value = _Global(pair[0], pair[1])
                    referenced.add(value.qualname)
                    note(value)
                else:
                    note(_UnresolvedGlobal())
                stack.append(_Unknown())
            elif name == "REDUCE":
                pair = take(2) or []
                if pair:
                    note(pair[0])
                    stack.append(_reduce_value(pair[0], pair[1]))
                else:
                    stack.append(_Unknown())
            elif name == "BUILD":
                pair = take(2) or []
                if pair:
                    obj, state = pair
                    note(obj)
                    if isinstance(obj, _ArrayWrapper):
                        position = reader.tell()
                        dtype = state.get("dtype") if isinstance(state, dict) else None
                        if _is_object_dtype(dtype):
                            # joblib writes object arrays as a nested pickle.
                            end = _nested_pickle_end(reader)
                            if end is None or end > size or _depth >= 2:
                                result.error = "joblib object array segment could not be read"
                                break
                            nested = scan_bytes(data[position:end], _depth + 1)
                            if nested.error:
                                result.error = "joblib object array: %s" % nested.error
                                break
                            executed.extend(nested.executed)
                            referenced.update(nested.globals)
                            result.skipped_segments.append((position, end - position))
                            reader.seek(end)
                        else:
                            skip = _array_skip(state, position)
                            if skip is None:
                                result.error = "joblib array segment length could not be determined"
                                break
                            if position + skip > size:
                                result.error = "joblib array segment exceeds the file"
                                break
                            result.skipped_segments.append((position, skip))
                            reader.seek(position + skip)
                    stack.append(obj)
                else:
                    stack.append(_Unknown())
            elif name == "NEWOBJ":
                pair = take(2) or []
                if pair:
                    note(pair[0])
                    stack.append(_new_obj(pair[0]))
                else:
                    stack.append(_Unknown())
            elif name == "NEWOBJ_EX":
                triple = take(3) or []
                if triple:
                    note(triple[0])
                    stack.append(_new_obj(triple[0]))
                else:
                    stack.append(_Unknown())
            elif name == "OBJ":
                index = -1
                for position in range(len(stack) - 1, -1, -1):
                    if stack[position] is _MARK:
                        index = position
                        break
                if index >= 0 and index + 1 < len(stack):
                    note(stack[index + 1])
                pop_to_mark()
                stack.append(_Unknown())
            elif name in ("EXT1", "EXT2", "EXT4"):
                stack.append(_UnresolvedGlobal("<extension>"))
            elif name in ("PERSID", "BINPERSID"):
                take(1)
                stack.append(_Unknown("<persistent>"))
            elif name == "NEXT_BUFFER":
                stack.append(_Unknown("<buffer>"))
            else:
                # Unknown opcode: keep going, the stream is untrusted data.
                continue

            if len(result.ops) > _MAX_OPS:
                result.truncated = True
                break
    except Exception as exc:  # noqa: BLE001 - malformed pickle is data, not a crash
        result.error = "could not disassemble pickle: %s" % exc

    result.globals = sorted(referenced)
    result.executed = sorted(set(executed))
    _classify_all(result)
    return result


def _dict_from(values: List[Any]) -> Dict[Any, Any]:
    result: Dict[Any, Any] = {}
    for index in range(0, len(values) - 1, 2):
        _dict_set(result, values[index], values[index + 1])
    return result


def _dict_set(target: Dict[Any, Any], key: Any, value: Any) -> None:
    try:
        target[key] = value
    except TypeError:
        pass


def _field_itemsize(field: Any) -> Optional[int]:
    if isinstance(field, _Dtype):
        return field.itemsize
    if isinstance(field, str):
        return dtype_itemsize(field)
    if isinstance(field, _Global):
        mapped = _BUILTIN_DTYPES.get(field.name)
        return dtype_itemsize(mapped) if mapped else None
    if isinstance(field, tuple) and len(field) == 2:
        shape, subfield = field
        base = _field_itemsize(subfield)
        if base is None or not isinstance(shape, (tuple, list)):
            return None
        total = 1
        for dimension in shape:
            if not isinstance(dimension, int) or dimension < 0:
                return None
            total *= dimension
        return base * total
    return None


def _structured_itemsize(spec: Any) -> Optional[int]:
    """Itemsize of ``numpy.dtype([('name', '<f8'), ...])`` (packed layout)."""
    if not isinstance(spec, (list, tuple)):
        return None
    total = 0
    for entry in spec:
        if not isinstance(entry, tuple) or len(entry) != 2:
            return None
        size = _field_itemsize(entry[1])
        if size is None:
            return None
        total += size
    return total


def _reduce_value(function: Any, arguments: Any) -> Any:
    if isinstance(function, _Global):
        module, name = function.module, function.name
        if (module == "numpy" or module.startswith("numpy.")) and name == "dtype":
            if isinstance(arguments, tuple) and arguments:
                spec = arguments[0]
                if isinstance(spec, str):
                    return _Dtype(spec, dtype_itemsize(spec))
                if isinstance(spec, _Global):
                    mapped = _BUILTIN_DTYPES.get(spec.name)
                    if mapped:
                        return _Dtype(mapped, dtype_itemsize(mapped))
                if isinstance(spec, dict):
                    size = spec.get("itemsize")
                    if isinstance(size, int) and size > 0:
                        return _Dtype("<structured>", size)
                if isinstance(spec, (list, tuple)):
                    size = _structured_itemsize(spec)
                    if size is not None:
                        return _Dtype("<structured>", size)
    return _Unknown()


def _new_obj(cls: Any) -> Any:
    if isinstance(cls, _Global) and cls.name == "NumpyArrayWrapper":
        return _ArrayWrapper()
    return _Unknown()


def _classify_all(result: PickleScan) -> None:
    dangerous: Set[str] = set()
    unknown: Set[str] = set()
    third_party: Set[str] = set()
    trusted: Set[str] = set()
    for qualname in set(result.executed):
        if qualname.startswith("<"):
            unknown.add(qualname)
            continue
        tier, normalised = classify(qualname)
        if tier == "dangerous":
            dangerous.add(normalised)
        elif tier == "trusted":
            trusted.add(normalised)
        elif tier == "third_party":
            third_party.add(normalised)
        else:
            unknown.add(normalised)

    result.dangerous = sorted(dangerous)
    result.unknown = sorted(unknown - dangerous - trusted - third_party)
    result.third_party = sorted(third_party - dangerous - trusted)
    result.trusted = sorted(trusted - dangerous)


def _split_global(arg: Any) -> Tuple[str, str]:
    """GLOBAL arguments arrive as "module name" (pickletools) or "module\\nname"."""
    if not isinstance(arg, str):
        return "", ""
    for separator in ("\n", " "):
        if separator in arg:
            module, _, name = arg.partition(separator)
            return module.strip(), name.strip()
    return "", arg.strip()
