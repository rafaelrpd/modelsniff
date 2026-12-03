from __future__ import annotations

import random
import struct

from samples import pe_stub

from modelsniff.cli import main, parse_size
from modelsniff.core import Severity
from modelsniff.detect import analyze_file
from modelsniff.formats import other

MIB = 1024 * 1024
BLOCK = bytes(range(256)) * 256  # 64 KiB, contains no signature by itself


def _build(path, size: int, patches: dict) -> None:
    with open(path, "wb") as handle:
        remaining = size
        while remaining > 0:
            piece = BLOCK[: min(len(BLOCK), remaining)]
            handle.write(piece)
            remaining -= len(piece)
    with open(path, "r+b") as handle:
        for offset, payload in patches.items():
            assert offset + len(payload) <= size
            handle.seek(offset)
            handle.write(payload)


def _elf() -> bytes:
    return b"\x7fELF" + bytes([2, 1, 1]) + b"\x00" * 57


def _macho_thin() -> bytes:
    return struct.pack("<IiiIIIiI", 0xFEEDFACF, 0x0100000C, 0, 2, 1, 0, 0, 0)


def _macho_fat() -> bytes:
    return struct.pack(">IIIIIII", 0xCAFEBABE, 1, 0x01000007, 3, 4096, 4096, 12)


def _adulterated_pe() -> bytes:
    header = bytearray(b"MZ" + b"\x00" * 0x3A)
    header[0x3C:0x40] = struct.pack("<I", 0xFFFFFFFF)
    return bytes(header) + b"This program cannot be run in DOS mode.\r\r\n$"


def test_pe_in_middle_of_big_file(tmp_path):
    target = tmp_path / "big.bin"
    _build(target, 20 * MIB, {9_000_000: pe_stub()})
    result = analyze_file(target)
    assert "EMBEDDED_PE" in result.codes
    assert result.severity == Severity.HIGH


def test_pe_at_start_of_big_file(tmp_path):
    target = tmp_path / "start.bin"
    _build(target, 12 * MIB, {0: pe_stub()})
    result = analyze_file(target)
    assert "EMBEDDED_PE" in result.codes


def test_pe_across_chunk_boundary(tmp_path):
    target = tmp_path / "boundary.bin"
    offset = 4 * MIB - 8
    _build(target, 12 * MIB, {offset: pe_stub()})
    result = analyze_file(target)
    hits = [f for f in result.findings if f.code == "EMBEDDED_PE"]
    assert hits
    assert "at offset %d" % offset in hits[0].message


def test_elf_in_middle(tmp_path):
    target = tmp_path / "elf.bin"
    _build(target, 10 * MIB, {5_000_000: _elf()})
    result = analyze_file(target)
    assert "EMBEDDED_ELF" in result.codes
    assert result.severity == Severity.HIGH


def test_macho_in_middle(tmp_path):
    target = tmp_path / "macho.bin"
    _build(target, 10 * MIB, {5_000_000: _macho_thin()})
    result = analyze_file(target)
    assert "EMBEDDED_MACHO" in result.codes


def test_macho_fat_in_middle(tmp_path):
    target = tmp_path / "fat.bin"
    _build(target, 10 * MIB, {5_000_000: _macho_fat()})
    result = analyze_file(target)
    assert "EMBEDDED_MACHO" in result.codes


def test_shebang_script_in_middle(tmp_path):
    target = tmp_path / "script.bin"
    _build(target, 10 * MIB, {5_000_000: b"\n#!/bin/sh\necho hello\n"})
    result = analyze_file(target)
    assert "EMBEDDED_SCRIPT" in result.codes
    assert result.severity == Severity.MEDIUM


def test_adulterated_pe_with_dos_stub(tmp_path):
    target = tmp_path / "dos.bin"
    _build(target, 10 * MIB, {5_000_000: _adulterated_pe()})
    result = analyze_file(target)
    assert "EMBEDDED_PE" in result.codes
    assert result.severity == Severity.HIGH


def test_java_class_is_not_macho(tmp_path):
    target = tmp_path / "Foo.class"
    target.write_bytes(b"\xca\xfe\xba\xbe" + struct.pack(">HH", 0, 52) + b"\x00" * 64)
    result = analyze_file(target)
    assert "EMBEDDED_MACHO" not in result.codes


def test_max_scan_truncates_and_scans_halves(tmp_path):
    target = tmp_path / "huge.bin"
    _build(target, 12 * MIB, {1 * MIB: pe_stub(), 11 * MIB: _elf()})

    result = analyze_file(target, max_scan_bytes=4 * MIB)

    assert "SCAN_TRUNCATED" in result.codes
    assert "EMBEDDED_PE" in result.codes
    assert "EMBEDDED_ELF" in result.codes
    truncated = next(f for f in result.findings if f.code == "SCAN_TRUNCATED")
    assert truncated.severity == Severity.MEDIUM


def test_executable_in_skipped_middle_is_not_reported(tmp_path):
    target = tmp_path / "middle.bin"
    _build(target, 12 * MIB, {6 * MIB: pe_stub()})

    result = analyze_file(target, max_scan_bytes=4 * MIB)

    assert "SCAN_TRUNCATED" in result.codes
    assert "EMBEDDED_PE" not in result.codes


def test_random_data_has_no_findings(tmp_path):
    target = tmp_path / "random.bin"
    target.write_bytes(random.Random(1).randbytes(64 * MIB))

    result = analyze_file(target)

    assert result.findings == []
    assert result.severity == Severity.NONE


def test_numpy_and_hdf5_blobs_have_no_findings(tmp_path):
    numpy_file = tmp_path / "array.npy"
    numpy_file.write_bytes(b"\x93NUMPY\x01\x00" + b"\x00" * 128 + random.Random(2).randbytes(4096))

    hdf5_file = tmp_path / "table.h5"
    hdf5_file.write_bytes(b"\x89HDF\r\n\x1a\n" + random.Random(3).randbytes(8192))

    for target in (numpy_file, hdf5_file):
        result = analyze_file(target)
        assert not [code for code in result.codes if code.startswith("EMBEDDED")]
        assert result.severity <= Severity.LOW


def test_default_limit_is_whole_file():
    assert other.DEFAULT_MAX_SCAN_BYTES is None


def test_cli_parses_max_scan(tmp_path, capsys):
    target = tmp_path / "cli.bin"
    _build(target, 12 * MIB, {1 * MIB: pe_stub()})

    code = main(["audit", str(target), "--max-scan", "4M", "--min-size", "0", "-q"])

    output = capsys.readouterr().out
    assert code == 2
    assert "SCAN_TRUNCATED" in output
    assert "EMBEDDED_PE" in output
    assert parse_size("4G") == 4 * 1024 ** 3
