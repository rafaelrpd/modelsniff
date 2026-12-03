"""Regression suite ported from the external adversarial harness.

Every check the harness performs is reproduced here with pytest, so CI keeps
covering it without depending on a file outside the repository.

The mutation fuzz is deterministic (``random.Random(7)``) and only asserts the
invariant that matters: one hostile file never aborts a scan.
"""

from __future__ import annotations

import json
import os
import pickle
import random

import pytest
from samples import (
    make_gguf,
    make_safetensors,
    make_zip,
    set_first_entry_flags,
)

from modelsniff.cli import main
from modelsniff.scan import scan

Q = ("--min-size", "0", "-q", "--no-table")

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


class _Rce:
    def __init__(self, command: str = "id") -> None:
        self.command = command

    def __reduce__(self):
        return (os.system, (self.command,))


def _rce(protocol: int = 2) -> bytes:
    return pickle.dumps(_Rce(), protocol=protocol)


def _short(text: str) -> bytes:
    return b"\x8c" + bytes([len(text)]) + text.encode()


def _run(capsys, *args) -> tuple:
    code = main(list(args))
    captured = capsys.readouterr()
    return code, captured.out + captured.err


# ---------------------------------------------------------------- harness checks


def test_baseline_rce_detected(tmp_path, capsys):
    target = tmp_path / "base.pkl"
    target.write_bytes(_rce())
    code, _ = _run(capsys, "audit", str(target), *Q)
    assert code == 2


def test_memo_evasion_detected(tmp_path, capsys):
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
    target = tmp_path / "evade.pkl"
    target.write_bytes(payload)
    code, _ = _run(capsys, "audit", str(target), *Q)
    assert code == 2


@pytest.mark.parametrize("module,name", CALLABLES, ids=[name for _module, name in CALLABLES])
def test_dangerous_callable_detected(tmp_path, capsys, module, name):
    payload = (
        b"\x80\x02c"
        + module.encode()
        + b"\n"
        + name.encode()
        + b"\nX\x02\x00\x00\x00idR."
    )
    target = tmp_path / "call.pkl"
    target.write_bytes(payload)
    code, output = _run(capsys, "audit", str(target), *Q)
    assert code == 2, output


def test_fifth_pickle_detected(tmp_path, capsys):
    entries = {"e%d/data.pkl" % i: pickle.dumps({}) for i in range(4)}
    entries["e5/evil.pkl"] = _rce()
    target = make_zip(tmp_path / "five.pt", entries)
    code, _ = _run(capsys, "audit", str(target), *Q)
    assert code == 2


def test_renamed_pickle_in_zip_detected(tmp_path, capsys):
    target = make_zip(
        tmp_path / "nopkl.pt",
        {"a/data.pkl.bak": _rce(), "a/data": b"x"},
    )
    code, _ = _run(capsys, "audit", str(target), *Q)
    assert code == 2


def test_unknown_extension_explicit_file_is_scanned(tmp_path, capsys):
    target = tmp_path / "evil.dat"
    target.write_bytes(_rce())
    code, _ = _run(capsys, "audit", str(target), *Q)
    assert code == 2


def test_nonexistent_path_is_nonzero(tmp_path, capsys):
    code, output = _run(capsys, "audit", str(tmp_path / "nonexistent_zzz"))
    assert code == 3
    assert "path not found" in output


def test_bad_zip_does_not_crash_scan(tmp_path, capsys):
    folder = tmp_path / "e"
    folder.mkdir()
    encrypted = make_zip(folder / "enc.pt", {"a/data.pkl": b"x"})
    set_first_entry_flags(encrypted, bit=0x40)
    (folder / "zbad.pkl").write_bytes(_rce())

    code, output = _run(capsys, "audit", str(folder), *Q)
    assert code == 2
    assert "PICKLE_RCE" in output
    assert "UNREADABLE" in output.upper()
    assert "Traceback" not in output


def test_sarif_with_relative_path_is_valid_json(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    make_safetensors(tmp_path / "m.safetensors")
    code, output = _run(capsys, "audit", ".", "--min-size", "0", "-q", "--format", "sarif")
    document = json.loads(output)
    assert code == 0
    assert document["version"] == "2.1.0"


def test_legit_pickle_is_not_high(tmp_path, capsys):
    import collections

    target = tmp_path / "legit.pkl"
    with open(target, "wb") as handle:
        pickle.dump(
            {"a": collections.OrderedDict(x=1), "b": [1, 2.0, "s"]},
            handle,
            protocol=4,
        )
    code, _ = _run(capsys, "audit", str(target), *Q)
    assert code < 2


# ---------------------------------------------------------------- mutation fuzz


def _seed_bytes(tmp_path) -> list:
    safetensors = make_safetensors(tmp_path / "seed.safetensors")
    gguf = make_gguf(
        tmp_path / "seed.gguf",
        metadata={"general.architecture": "llama"},
        tensors=[("w", [4], 0)],
        data=b"\x00" * 16,
    )
    archive = make_zip(tmp_path / "seed.pt", {"a/data.pkl": pickle.dumps({"x": 1})})
    seeds = []
    for path, extension in (
        (safetensors, ".safetensors"),
        (gguf, ".gguf"),
        (archive, ".pt"),
    ):
        seeds.append((extension, path.read_bytes()))
        path.unlink()
    seeds.append((".pkl", _rce()))
    return seeds


def _mutate(rng: random.Random, data: bytes) -> bytes:
    buffer = bytearray(data)
    choice = rng.randrange(5)
    if choice == 0 and buffer:
        index = rng.randrange(len(buffer))
        buffer[index] ^= 1 << rng.randrange(8)
    elif choice == 1 and buffer:
        buffer = buffer[: rng.randrange(len(buffer))]
    elif choice == 2:
        index = rng.randrange(len(buffer) + 1)
        buffer[index:index] = bytes(rng.randrange(256) for _ in range(rng.randrange(1, 8)))
    elif choice == 3 and len(buffer) > 1:
        index = rng.randrange(len(buffer))
        end = min(len(buffer), index + rng.randrange(1, 8))
        del buffer[index:end]
    elif buffer:
        index = rng.randrange(len(buffer))
        end = min(len(buffer), index + rng.randrange(1, 16))
        buffer[index:end] = b"\x00" * (end - index)
    return bytes(buffer)


def test_mutation_fuzz_never_aborts_scan(tmp_path):
    rng = random.Random(7)
    seeds = _seed_bytes(tmp_path)
    folder = tmp_path / "fuzz"
    folder.mkdir()

    expected = set()
    for index in range(300):
        extension, data = seeds[index % len(seeds)]
        target = folder / ("m%03d%s" % (index, extension))
        target.write_bytes(_mutate(rng, data))
        expected.add(target.name)

    results = list(scan([str(folder)], min_size=0))

    assert len(results) == len(expected)
    assert {result.path.name for result in results} == expected
    assert all(result.path for result in results)
