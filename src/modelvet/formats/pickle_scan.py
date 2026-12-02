"""Pickle inspection without deserialising.

``torch.load`` on an untrusted ``.pt``/``.pth``/``.ckpt`` runs whatever the
pickle says. We disassemble the opcodes with :mod:`pickletools` and flag
``REDUCE``/``BUILD``/``NEWOBJ`` calls into modules that can execute commands.

No untrusted bytes are ever executed or imported here.
"""

from __future__ import annotations

import io
import pickletools
import re
from dataclasses import dataclass, field
from typing import List, Set

__all__ = ["PickleScan", "scan_bytes", "suspicious_text", "MAX_PICKLE_BYTES"]

MAX_PICKLE_BYTES = 200 * 1024 * 1024
_MAX_OPS = 4_000_000

# Modules whose callables can execute commands or touch the network.
DANGEROUS_MODULES = {
    "os", "posix", "nt", "ntpath", "subprocess", "socket", "pty", "sys",
    "ctypes", "importlib", "runpy", "shutil", "platform", "webbrowser",
    "requests", "urllib", "urllib2", "http", "pickle", "cPickle", "marshal",
    "code", "codeop", "commands", "popen2", "distutils", "setuptools",
    "io", "_io", "codecs",
}

# Fully-qualified callables that are dangerous even from a benign module.
DANGEROUS_CALLABLES = {
    "builtins.eval", "builtins.exec", "builtins.execfile", "builtins.compile",
    "builtins.__import__", "builtins.open", "io.open",
    "pickle.loads", "pickle.load", "marshal.loads",
}

EXECUTING_OPS = {"REDUCE", "BUILD", "INST", "OBJ", "NEWOBJ", "NEWOBJ_EX"}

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


@dataclass
class PickleScan:
    globals: List[str] = field(default_factory=list)
    ops: List[str] = field(default_factory=list)
    dangerous: List[str] = field(default_factory=list)
    truncated: bool = False
    error: str = ""

    @property
    def ok(self) -> bool:
        return not self.dangerous and not self.error


def scan_bytes(data: bytes) -> PickleScan:
    """Disassemble a pickle stream and report dangerous globals."""
    result = PickleScan()
    if len(data) > MAX_PICKLE_BYTES:
        result.truncated = True
        data = data[:MAX_PICKLE_BYTES]

    strings: List[str] = []
    try:
        for op, arg, _pos in pickletools.genops(io.BytesIO(data)):
            result.ops.append(op.name)
            if op.name in ("GLOBAL", "INST"):
                if isinstance(arg, str):
                    # Protocol 0/1 encode "module name" separated by a space.
                    result.globals.append(arg.replace(" ", ".", 1) if " " in arg else arg)
                elif isinstance(arg, tuple):
                    result.globals.append(".".join(map(str, arg)))
            elif op.name in ("SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE"):
                strings.append(arg)
                if len(strings) > 8:
                    strings.pop(0)
            elif op.name == "STACK_GLOBAL":
                # Protocol 4+: module and name are pushed on the stack first.
                if len(strings) >= 2:
                    result.globals.append("%s.%s" % (strings[-2], strings[-1]))
            if len(result.ops) > _MAX_OPS:
                result.truncated = True
                break
    except Exception as exc:  # noqa: BLE001 - malformed pickle is data, not a crash
        result.error = "could not disassemble pickle: %s" % exc
        return result

    if not (set(result.ops) & EXECUTING_OPS):
        return result

    dangerous: Set[str] = set()
    for qualname in set(result.globals):
        module, _, attr = qualname.rpartition(".")
        if qualname in DANGEROUS_CALLABLES:
            dangerous.add(qualname)
        elif module.split(".")[0] in DANGEROUS_MODULES:
            dangerous.add(qualname)
        elif module in ("builtins", "") and attr in {"eval", "exec", "execfile", "compile"}:
            dangerous.add(qualname)
    result.dangerous = sorted(dangerous)
    return result
