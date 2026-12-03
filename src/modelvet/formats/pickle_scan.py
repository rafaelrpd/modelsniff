"""Pickle inspection without deserialising.

``torch.load`` on an untrusted ``.pt``/``.pth``/``.ckpt`` runs whatever the
pickle says. We disassemble the opcodes with :mod:`pickletools` and emulate
just enough of the pickle virtual machine (stack + memo) to know *which*
global each executing opcode really calls.

The emulation is deliberately shallow: it never imports, resolves or calls
anything. It tracks strings, the memo table and global references. When a
``STACK_GLOBAL`` cannot be resolved, the result is treated as unknown and
therefore suspicious.

Classification is an allowlist. Legitimate model checkpoints only use a small
set of globals (``collections.OrderedDict``, torch rebuild helpers, numpy
reconstructors...). Anything outside it that is actually called is reported:
``PICKLE_RCE`` (HIGH) for modules that can execute or touch the system,
``PICKLE_UNKNOWN_GLOBAL`` (MEDIUM) for everything else.
"""

from __future__ import annotations

import io
import pickletools
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set

__all__ = [
    "PickleScan",
    "scan_bytes",
    "suspicious_text",
    "MAX_PICKLE_BYTES",
    "ALLOWED_GLOBALS",
    "HIGH_RISK_MODULES",
    "HIGH_RISK_PREFIXES",
    "is_allowed",
]

MAX_PICKLE_BYTES = 200 * 1024 * 1024
_MAX_OPS = 4_000_000

EXECUTING_OPS = {"REDUCE", "BUILD", "INST", "OBJ", "NEWOBJ", "NEWOBJ_EX"}

# ---------------------------------------------------------------- allowlist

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

ALLOWED_GLOBALS: Set[str] = {
    # plain Python containers and scalar constructors
    "builtins.set", "builtins.frozenset", "builtins.slice", "builtins.complex",
    "builtins.bytearray", "builtins.object", "builtins.dict", "builtins.list",
    "builtins.tuple", "builtins.int", "builtins.float", "builtins.str",
    "builtins.bytes", "builtins.bool", "builtins.range",
    "builtins.Ellipsis", "builtins.NotImplemented",
    # Python 2 spellings that still appear in old torch checkpoints
    "__builtin__.set", "__builtin__.frozenset", "__builtin__.slice",
    "__builtin__.complex", "__builtin__.bytearray", "__builtin__.object",
    "__builtin__.dict", "__builtin__.list", "__builtin__.tuple",
    "__builtin__.int", "__builtin__.float", "__builtin__.str",
    "__builtin__.bytes", "__builtin__.bool", "__builtin__.range",
    "__builtin__.unicode", "__builtin__.long", "__builtin__.basestring",
    # pickle's own reconstruction helpers
    "copyreg._reconstructor", "copy_reg._reconstructor",
    "_codecs.encode",
    # containers that model configs and state dicts use
    "collections.OrderedDict", "collections.defaultdict", "collections.Counter",
    "collections.deque",
    # benign value objects
    "datetime.datetime", "datetime.date", "datetime.time", "datetime.timedelta",
    "datetime.timezone", "decimal.Decimal", "fractions.Fraction", "uuid.UUID",
    # numpy array reconstruction
    "numpy.core.multiarray._reconstruct", "numpy._core.multiarray._reconstruct",
    "numpy.core.multiarray.scalar", "numpy._core.multiarray.scalar",
    "numpy.ndarray", "numpy.dtype",
    "numpy.random._pickle.__randomstate_ctor",
    "numpy.random._pickle._bit_generator_ctor",
    # scipy sparse matrices (common in checkpoint metadata, e.g. SMPL data)
    "scipy.sparse._csc.csc_matrix", "scipy.sparse._csr.csr_matrix",
    "scipy.sparse._coo.coo_matrix", "scipy.sparse._lil.lil_matrix",
    "scipy.sparse._dok.dok_matrix", "scipy.sparse._bsr.bsr_matrix",
    "scipy.sparse.csc_matrix", "scipy.sparse.csr_matrix",
    "scipy.sparse.coo_matrix", "scipy.sparse.lil_matrix",
    "scipy.sparse.dok_matrix", "scipy.sparse.bsr_matrix",
    "scipy.sparse._compressed._cs_matrix", "scipy.sparse._data._data_matrix",
    "scipy.sparse._base.spmatrix",
    # torch tensor rebuild helpers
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

# ---------------------------------------------------------------- risk tiers

# Modules that can execute code, touch the network or write files. Any
# non-allowlisted global from these is HIGH.
HIGH_RISK_MODULES: Set[str] = {
    "os", "posix", "nt", "ntpath", "subprocess", "socket", "pty", "sys",
    "ctypes", "importlib", "runpy", "shutil", "platform", "webbrowser",
    "requests", "urllib", "urllib2", "http", "pickle", "cPickle", "marshal",
    "code", "codeop", "commands", "popen2", "distutils", "setuptools",
    "io", "_io", "codecs", "builtins", "__builtin__",
    # audit C2: callables that reach the interpreter or the filesystem
    "timeit", "bdb", "cProfile", "profile", "trace", "lib2to3", "operator",
    "asyncio", "multiprocessing", "tarfile", "zipfile", "shelve", "glob",
    "pathlib", "site", "sysconfig",
}

HIGH_RISK_PREFIXES = (
    "numpy.testing",
    "torch.utils.bottleneck",
    "torch.utils.cpp_extension",
)


def is_allowed(qualname: str) -> bool:
    """True when a global is known-safe for model checkpoints."""
    return qualname in ALLOWED_GLOBALS


def _module_of(qualname: str) -> str:
    module, _, _name = qualname.rpartition(".")
    return module


def _is_high_risk(module: str) -> bool:
    if not module:
        return False
    top = module.split(".")[0]
    if top in HIGH_RISK_MODULES or module in HIGH_RISK_MODULES:
        return True
    return any(module == prefix or module.startswith(prefix + ".") for prefix in HIGH_RISK_PREFIXES)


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


# ---------------------------------------------------------------- scan model


@dataclass
class PickleScan:
    globals: List[str] = field(default_factory=list)   # every global referenced
    executed: List[str] = field(default_factory=list)  # globals actually called
    ops: List[str] = field(default_factory=list)
    dangerous: List[str] = field(default_factory=list)  # HIGH: known risky
    unknown: List[str] = field(default_factory=list)    # MEDIUM: not allowlisted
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


_MARK = object()


def _split_global(arg: Any) -> tuple:
    """GLOBAL arguments arrive as "module name" (pickletools) or "module\\nname"."""
    if not isinstance(arg, str):
        return "", ""
    for separator in ("\n", " "):
        if separator in arg:
            module, _, name = arg.partition(separator)
            return module.strip(), name.strip()
    return "", arg.strip()


def scan_bytes(data: bytes) -> PickleScan:
    """Disassemble and emulate a pickle stream, reporting executed globals."""
    result = PickleScan()
    if len(data) > MAX_PICKLE_BYTES:
        result.truncated = True
        data = data[:MAX_PICKLE_BYTES]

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

    def pop_to_mark() -> None:
        while stack and stack[-1] is not _MARK:
            stack.pop()
        if stack and stack[-1] is _MARK:
            stack.pop()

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

    try:
        for op, arg, _pos in pickletools.genops(io.BytesIO(data)):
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
            elif name in ("EMPTY_TUPLE", "EMPTY_LIST", "EMPTY_DICT", "EMPTY_SET"):
                stack.append(_Unknown())
            elif name in ("LIST", "DICT", "SET", "FROZENSET", "TUPLE"):
                pop_to_mark()
                stack.append(_Unknown())
            elif name in ("TUPLE1", "TUPLE2", "TUPLE3"):
                take({"TUPLE1": 1, "TUPLE2": 2, "TUPLE3": 3}[name])
                stack.append(_Unknown())
            elif name == "APPEND":
                take(1)
            elif name in ("APPENDS", "SETITEMS", "ADDITEMS"):
                pop_to_mark()
            elif name == "SETITEM":
                take(2)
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
                if len(pair) == 2 and all(isinstance(x, str) for x in pair):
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
                stack.append(_Unknown())
            elif name == "BUILD":
                pair = take(2) or []
                if pair:
                    note(pair[0])
                    stack.append(pair[0])
                else:
                    stack.append(_Unknown())
            elif name == "NEWOBJ":
                pair = take(2) or []
                if pair:
                    note(pair[0])
                stack.append(_Unknown())
            elif name == "NEWOBJ_EX":
                triple = take(3) or []
                if triple:
                    note(triple[0])
                stack.append(_Unknown())
            elif name == "OBJ":
                index = -1
                for i in range(len(stack) - 1, -1, -1):
                    if stack[i] is _MARK:
                        index = i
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

    dangerous: Set[str] = set()
    unknown: Set[str] = set()
    for qualname in set(executed):
        if qualname.startswith("<"):
            unknown.add(qualname)
            continue
        if is_allowed(qualname):
            continue
        if _is_high_risk(_module_of(qualname)):
            dangerous.add(qualname)
        else:
            unknown.add(qualname)

    result.dangerous = sorted(dangerous)
    result.unknown = sorted(unknown - dangerous)
    return result
