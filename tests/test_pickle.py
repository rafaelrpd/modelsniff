from __future__ import annotations

import pickle

import pytest
from samples import pickle_clean, pickle_rce

from modelsniff.core import Severity
from modelsniff.detect import analyze_file
from modelsniff.formats import pickle_scan

# The callables the audit harness requires to be HIGH.
CALLABLES = [
    ("builtins", "getattr"),
    ("subprocess", "Popen"),
    ("timeit", "timeit"),
    ("numpy.testing._private.utils", "runstring"),
    ("pty", "spawn"),
    ("operator", "attrgetter"),
    ("ctypes", "CDLL"),
    ("builtins", "breakpoint"),
    ("builtins", "exec"),
    ("torch.utils.bottleneck.__main__", "run_cprofile"),
    ("multiprocessing.util", "spawnv_passfds"),
    ("asyncio.subprocess", "create_subprocess_shell"),
    ("bdb", "Bdb"),
    ("cProfile", "run"),
    ("profile", "run"),
    ("trace", "Trace"),
    ("lib2to3.pgen2.driver", "load_grammar"),
    ("tarfile", "open"),
    ("zipfile", "ZipFile"),
    ("builtins", "map"),
    ("shelve", "open"),
    ("glob", "glob"),
    ("pathlib", "Path"),
]


def _short(s: str) -> bytes:
    return b"\x8c" + bytes([len(s)]) + s.encode()


def _global_pickle(module: str, name: str, arg: str = "id") -> bytes:
    """Protocol 2 pickle calling module.name(arg)."""
    return (
        b"\x80\x02c"
        + module.encode()
        + b"\n"
        + name.encode()
        + b"\nX"
        + len(arg).to_bytes(4, "little")
        + arg.encode()
        + b"R."
    )


def _stack_global_pickle(module: str, name: str, arg: str = "id") -> bytes:
    return (
        b"\x80\x04"
        + _short(module)
        + b"\x94"
        + _short(name)
        + b"\x94h\x00h\x01\x93"
        + _short(arg)
        + b"\x85R."
    )


# ---------------------------------------------------------------- baseline


def test_rce_in_protocol_2_pickle(tmpfile):
    path = pickle_rce(tmpfile("evil.pkl"), protocol=2)
    result = analyze_file(path)
    assert "PICKLE_RCE" in result.codes
    assert result.severity == Severity.HIGH


def test_rce_in_protocol_4_pickle_uses_stack_global(tmpfile):
    path = pickle_rce(tmpfile("evil4.pkl"), protocol=4)
    result = analyze_file(path)
    assert "PICKLE_RCE" in result.codes
    assert any("system" in g for g in result.meta.get("globals", []))


def test_stack_global_resolves_non_os_module(tmpfile):
    path = tmpfile("subproc.pkl")
    path.write_bytes(_stack_global_pickle("subprocess", "Popen"))
    result = analyze_file(path)
    assert "PICKLE_RCE" in result.codes
    assert "subprocess.Popen" in result.meta["globals"]


# ---------------------------------------------------------------- memo bypass


def test_memo_evasion_is_resolved(tmpfile):
    """Junk strings plus POP used to hide the real module/name from a naive scanner."""
    payload = (
        b"\x80\x04"
        + _short("os")
        + b"\x94"
        + _short("system")
        + b"\x94"
        + _short("a")
        + _short("b")
        + _short("c")
        + b"000"
        + b"h\x00h\x01\x93"
        + _short("id")
        + b"\x85R."
    )
    path = tmpfile("evade.pkl")
    path.write_bytes(payload)
    result = analyze_file(path)
    assert "PICKLE_RCE" in result.codes
    assert "os.system" in result.meta["globals"]


def test_long_memo_indices_resolve():
    """LONG_BINPUT + LONG_BINGET must address the same slots."""
    payload = (
        b"\x80\x04"
        + _short("os")
        + b"\x94"          # MEMOIZE -> 0
        + _short("system")
        + b"\x94"          # MEMOIZE -> 1
        + b"j\x00\x00\x00\x00"   # LONG_BINGET 0
        + b"j\x01\x00\x00\x00"   # LONG_BINGET 1
        + b"\x93"
        + _short("id")
        + b"\x85R."
    )
    scan = pickle_scan.scan_bytes(payload)
    assert scan.dangerous == ["os.system"]


def test_unresolvable_stack_global_is_suspicious():
    payload = (
        b"\x80\x04"
        + b"\x86"          # TUPLE2 from empty stack -> not two strings
        + b"\x93"          # STACK_GLOBAL
        + b")R."
    )
    scan = pickle_scan.scan_bytes(payload)
    assert scan.unknown or scan.dangerous


# ---------------------------------------------------------------- allowlist


@pytest.mark.parametrize("module,name", CALLABLES, ids=[n for _m, n in CALLABLES])
def test_dangerous_callable_is_high(tmpfile, module, name):
    path = tmpfile("call.pkl")
    path.write_bytes(_global_pickle(module, name))
    result = analyze_file(path)
    assert "PICKLE_RCE" in result.codes
    assert result.severity == Severity.HIGH


def _torch_style_checkpoint() -> bytes:
    """Protocol 2 pickle using GLOBAL for torch rebuild + OrderedDict, no torch import."""
    return (
        b"\x80\x02"
        b"ccollections\nOrderedDict\n"
        b")R"
        b"0"
        b"ctorch._utils\n_rebuild_tensor_v2\n"
        b"(NNNNNNtR."
    )


def test_torch_style_checkpoint_is_not_high(tmpfile):
    path = tmpfile("checkpoint.pkl")
    path.write_bytes(_torch_style_checkpoint())
    result = analyze_file(path)
    assert "PICKLE_RCE" not in result.codes
    assert result.severity < Severity.HIGH
    scan = pickle_scan.scan_bytes(_torch_style_checkpoint())
    assert "collections.OrderedDict" in scan.executed
    assert "torch._utils._rebuild_tensor_v2" in scan.executed


def test_unknown_non_risky_global_is_medium(tmpfile):
    path = tmpfile("unknown.pkl")
    path.write_bytes(b"\x80\x02cmypkg.submod\nthing\n)R.")
    result = analyze_file(path)
    assert "PICKLE_RCE" not in result.codes
    assert "PICKLE_UNKNOWN_GLOBAL" in result.codes
    assert result.severity == Severity.MEDIUM


def test_scipy_sparse_constructor_is_allowed(tmpfile):
    path = tmpfile("sparse.pkl")
    path.write_bytes(b"\x80\x02cscipy.sparse._csc\ncsc_matrix\n)R.")
    result = analyze_file(path)
    assert "PICKLE_RCE" not in result.codes
    assert "PICKLE_UNKNOWN_GLOBAL" not in result.codes


def test_build_on_plain_object_is_not_suspicious(tmpfile):
    """BUILD on a container is not an unresolved global; it must not be flagged."""
    path = tmpfile("build.pkl")
    path.write_bytes(b"\x80\x04}Nb.")
    result = analyze_file(path)
    assert result.findings == []


def test_clean_pickle_is_not_flagged(tmpfile):
    path = pickle_clean(tmpfile("clean.pkl"))
    result = analyze_file(path)
    assert result.findings == []


def test_pickle_is_never_executed(tmpfile):
    marker = tmpfile("pwned.txt")

    class Bomb:
        def __reduce__(self):
            return (open, (str(marker), "w"))

    path = tmpfile("bomb.pkl")
    path.write_bytes(pickle.dumps(Bomb(), protocol=4))
    result = analyze_file(path)
    assert "PICKLE_RCE" in result.codes
    assert not marker.exists()


# ---------------------------------------------------------------- limits


def test_truncated_by_size_cap(tmpfile, monkeypatch):
    monkeypatch.setattr(pickle_scan, "MAX_PICKLE_BYTES", 16)
    path = pickle_clean(tmpfile("big.pkl"))
    result = analyze_file(path)
    assert "PICKLE_TRUNCATED" in result.codes


def test_truncated_by_op_cap(monkeypatch):
    monkeypatch.setattr(pickle_scan, "_MAX_OPS", 2)
    scan = pickle_scan.scan_bytes(pickle.dumps({"a": 1, "b": 2}, protocol=4))
    assert scan.truncated


def test_unreadable_pickle_reports_finding(tmpfile):
    path = tmpfile("bad.pkl")
    path.write_bytes(b"\x80\x05\xff\xff\xff\xff")
    result = analyze_file(path)
    assert "PICKLE_UNREADABLE" in result.codes
    assert result.severity == Severity.MEDIUM
