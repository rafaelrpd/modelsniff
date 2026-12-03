from __future__ import annotations

from samples import pe_stub

from modelsniff.pe import find_elf, find_pe


def test_pe_stub_is_found(tmpfile):
    path = tmpfile("blob.bin")
    path.write_bytes(b"\x00" * 1024 + pe_stub())
    hits = find_pe(path)
    assert hits == [1024]


def test_random_mz_bytes_are_ignored(tmpfile):
    # "MZ" occurs by chance in quantized data; without a PE signature it is noise.
    path = tmpfile("noise.bin")
    path.write_bytes((b"MZ" + b"garbage!" * 4) * 200)
    assert find_pe(path) == []


def test_respects_start_offset(tmpfile):
    path = tmpfile("blob2.bin")
    path.write_bytes(pe_stub() + b"\x00" * 128 + pe_stub())
    first, second = find_pe(path)
    assert second > first
    assert find_pe(path, start=first + 1) == [second]


def test_elf_detection(tmpfile):
    path = tmpfile("elf.bin")
    elf = b"\x7fELF\x02\x01" + b"\x00" * 58
    path.write_bytes(b"\x00" * 64 + elf)
    hits = find_elf(path)
    assert hits == [64]
