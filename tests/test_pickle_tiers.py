from __future__ import annotations

import pytest

from modelsniff.cli import main
from modelsniff.core import Severity
from modelsniff.detect import analyze_file


def _call(module: str, name: str, argument: str = "id") -> bytes:
    raw = argument.encode()
    return (
        b"\x80\x02c"
        + module.encode()
        + b"\n"
        + name.encode()
        + b"\nX"
        + len(raw).to_bytes(4, "little")
        + raw
        + b"\x85R."
    )


def _scan(tmp_path, payload: bytes, name: str = "case.pkl"):
    target = tmp_path / name
    target.write_bytes(payload)
    return analyze_file(target)


# ---------------------------------------------------------------- T-D


@pytest.mark.parametrize(
    "module,name",
    [
        ("numpy", "load"),
        ("numpy", "loadtxt"),
        ("numpy", "save"),
        ("numpy", "getattr"),
        ("pandas", "read_pickle"),
        ("pandas.io.pickle", "read_pickle"),
        ("pandas", "eval"),
        ("joblib", "load"),
        ("torch", "load"),
        ("torch.hub", "load"),
        ("sklearn.externals.joblib", "load"),
        ("numpy.testing._private.utils", "runstring"),
        ("__builtin__", "eval"),
    ],
)
def test_dangerous_callable_wins_over_trusted_prefix(tmp_path, module, name):
    result = _scan(tmp_path, _call(module, name))
    assert "PICKLE_RCE" in result.codes
    assert result.severity == Severity.HIGH


def test_memmap_is_medium_not_high(tmp_path):
    result = _scan(tmp_path, _call("numpy", "memmap"))
    assert "PICKLE_RCE" not in result.codes
    assert "PICKLE_UNKNOWN_GLOBAL" in result.codes
    assert result.severity == Severity.MEDIUM


# ---------------------------------------------------------------- T-B


@pytest.mark.parametrize(
    "module,name",
    [
        ("numba.core.environment", "_rebuild_env"),
        ("numba.core.funcdesc", "PythonFunctionDescriptor"),
        ("numba.core.types.abstract", "_type_reconstructor"),
        ("numba.core.typing.templates", "Signature"),
        ("xgboost.core", "Booster"),
    ],
)
def test_known_ml_library_is_low(tmp_path, module, name):
    result = _scan(tmp_path, _call(module, name))
    assert "PICKLE_THIRD_PARTY_GLOBAL" in result.codes
    assert "PICKLE_RCE" not in result.codes
    assert result.severity == Severity.LOW


def test_third_party_does_not_fail_the_cli(tmp_path, capsys):
    target = tmp_path / "numba.pkl"
    target.write_bytes(_call("numba.core.environment", "_rebuild_env"))

    code = main(["audit", str(target), "--min-size", "0", "-q"])

    output = capsys.readouterr().out
    assert code == 0
    assert "PICKLE_THIRD_PARTY_GLOBAL" in output


# ---------------------------------------------------------------- T-A


@pytest.mark.parametrize(
    "module,name",
    [
        ("pandas", "DataFrame"),
        ("sklearn.pipeline", "Pipeline"),
        ("numpy._core.numeric", "_frombuffer"),
        ("numpy.core.multiarray", "_reconstruct"),
        ("scipy.sparse._csc", "csc_matrix"),
        ("collections", "OrderedDict"),
        ("joblib.numpy_pickle", "NumpyArrayWrapper"),
    ],
)
def test_trusted_global_is_clean(tmp_path, module, name):
    result = _scan(tmp_path, _call(module, name))
    assert result.findings == []
    assert any(module in item for item in result.meta.get("trusted_globals", []))


# ---------------------------------------------------------------- py2 aliases


@pytest.mark.parametrize(
    "module,name",
    [
        ("__builtin__", "xrange"),
        ("__builtin__", "unicode"),
        ("copy_reg", "_reconstructor"),
        ("exceptions", "OSError"),
    ],
)
def test_python2_aliases_are_trusted(tmp_path, module, name):
    result = _scan(tmp_path, _call(module, name))
    assert result.findings == []


def test_python2_alias_does_not_hide_a_dangerous_builtin(tmp_path):
    result = _scan(tmp_path, _call("__builtin__", "eval"))
    assert "PICKLE_RCE" in result.codes

# ---------------------------------------------------------------- narrowed T-A

HIGH_CASES = [
    ("numpy", "load"),
    ("numpy", "loadtxt"),
    ("numpy", "save"),
    ("pandas", "read_pickle"),
    ("pandas.io.pickle", "read_pickle"),
    ("joblib", "load"),
    ("torch", "load"),
    ("torch.hub", "load"),
    ("sklearn.externals.joblib", "load"),
    ("sklearn.datasets", "fetch_openml"),
    ("sklearn.datasets", "fetch_20newsgroups"),
    ("sklearn.utils._testing", "assert_run_python_script_without_output"),
    ("scipy.io", "loadmat"),
    ("scipy.io", "savemat"),
    ("numpy.f2py", "crackfortran"),
    ("numpy.lib.npyio", "NpzFile"),
    ("pandas", "HDFStore"),
    ("pandas", "ExcelWriter"),
    ("pandas", "ExcelFile"),
    ("pandas", "TextFileReader"),
    ("pandas.io.pytables", "HDFStore"),
    ("joblib", "Memory"),
    ("joblib", "Parallel"),
    ("torch.multiprocessing", "Process"),
    ("joblib.externals.loky", "ProcessPoolExecutor"),
]

MEDIUM_CASES = [
    ("numpy", "os"),
    ("collections", "os"),
    ("scipy.io", "imsave"),
    ("scipy.io", "whosmat"),
    ("pandas.io.formats.style", "Styler"),
    ("numpy.ma.core", "some_lowercase_helper"),
    ("pandas.core.indexes.base", "some_lowercase_helper"),
]


@pytest.mark.parametrize("module,name", HIGH_CASES, ids=["%s.%s" % item for item in HIGH_CASES])
def test_trusted_prefix_blocklist_and_io_are_high(tmp_path, module, name):
    result = _scan(tmp_path, _call(module, name))
    assert result.severity == Severity.HIGH
    assert "PICKLE_RCE" in result.codes


@pytest.mark.parametrize(
    "module,name", MEDIUM_CASES, ids=["%s.%s" % item for item in MEDIUM_CASES]
)
def test_lowercase_under_trusted_prefix_is_medium(tmp_path, module, name):
    result = _scan(tmp_path, _call(module, name))
    assert result.severity == Severity.MEDIUM
    assert "PICKLE_UNKNOWN_GLOBAL" in result.codes
    assert "PICKLE_RCE" not in result.codes


def test_explicitly_allowlisted_lowercase_name_stays_clean(tmp_path):
    for module, name in (
        ("numpy", "ndarray"),
        ("numpy", "dtype"),
        ("collections", "defaultdict"),
        ("torch", "device"),
    ):
        result = _scan(tmp_path, _call(module, name), name="case.pkl")
        assert result.findings == [], (module, name, [f.code for f in result.findings])
