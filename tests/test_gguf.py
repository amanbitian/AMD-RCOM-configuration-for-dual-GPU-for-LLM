from __future__ import annotations

from pathlib import Path

import pytest

from dual_gpu_setup import gguf


def test_round_trips_scalars_and_strings(gguf_writer):
    path = gguf_writer("model.gguf", {
        "general.architecture": "llama",
        "llama.block_count": 32,
        "llama.embedding_length": 4096,
    })
    meta = gguf.read_metadata(path)
    assert meta["general.architecture"] == "llama"
    assert meta["llama.block_count"] == 32
    assert meta["llama.embedding_length"] == 4096


def test_round_trips_int_array(gguf_writer):
    path = gguf_writer("model.gguf", {
        "general.architecture": "gemma4",
        "gemma4.attention.head_count_kv": [8, 8, 2, 8, 8, 2],
    })
    meta = gguf.read_metadata(path)
    assert meta["gemma4.attention.head_count_kv"] == [8, 8, 2, 8, 8, 2]


def test_round_trips_bool_array(gguf_writer):
    path = gguf_writer("model.gguf", {
        "general.architecture": "gemma4",
        "gemma4.attention.sliding_window_pattern": [True, True, False, True, True, False],
    })
    meta = gguf.read_metadata(path)
    assert meta["gemma4.attention.sliding_window_pattern"] == [True, True, False, True, True, False]


def test_wanted_keys_skips_everything_else(gguf_writer):
    """The whole point of the skip path: unwanted keys must not corrupt subsequent reads,
    and the wanted key's value must come out identical to a full parse."""
    path = gguf_writer("model.gguf", {
        "general.architecture": "llama",
        "llama.block_count": 32,
        "llama.some_huge_array": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        "llama.some_string_array": ["alpha", "beta", "gamma"],
        "llama.embedding_length": 4096,
    })
    full = gguf.read_metadata(path)
    targeted = gguf.read_metadata(path, wanted_keys={"general.architecture", "llama.embedding_length"})
    assert targeted == {
        "general.architecture": full["general.architecture"],
        "llama.embedding_length": full["llama.embedding_length"],
    }


def test_tensor_inventory_detects_embedded_mtp_without_reading_data(gguf_writer):
    path = gguf_writer(
        "mtp.gguf",
        {"general.architecture": "qwen35"},
        ["blk.0.attn_q.weight", "blk.64.nextn.eh_proj.weight"],
    )
    assert gguf.tensor_names(path) == ["blk.0.attn_q.weight", "blk.64.nextn.eh_proj.weight"]
    assert gguf.has_embedded_mtp(path) is True

    plain = gguf_writer("plain.gguf", {"general.architecture": "qwen35"}, ["output.weight"])
    assert gguf.has_embedded_mtp(plain) is False


def test_qwen4_ple_and_mtp_can_be_in_later_shards(gguf_writer):
    first = gguf_writer("qwen4-00001-of-00003.gguf", {"tokenizer.ggml.pre": "qwen4"}, ["output.weight"])
    second = gguf_writer("qwen4-00002-of-00003.gguf", {}, ["blk.40.nextn.eh_proj.weight"])
    assert gguf.model_file_error(first).endswith("qwen4-00003-of-00003.gguf")
    assert gguf.qwen4_ple_bytes(first) == 0

    third = gguf_writer("qwen4-00003-of-00003.gguf", {"general.alignment": 64}, [gguf.QWEN4_PLE])
    data_start = (third.stat().st_size + 63) // 64 * 64
    with third.open("r+b") as handle:
        handle.truncate(data_start + 512)
    assert gguf.model_file_error(first) is None
    assert "first GGUF shard" in gguf.model_file_error(second)
    assert gguf.has_embedded_mtp(first)
    assert gguf.qwen4_ple_bytes(first) == 512


def test_bad_magic_raises(tmp_path: Path):
    path = tmp_path / "not_gguf.bin"
    path.write_bytes(b"NOPE" + b"\x00" * 20)
    with pytest.raises(gguf.GGUFParseError):
        gguf.read_metadata(path)


def test_truncated_file_raises(gguf_writer):
    path = gguf_writer("model.gguf", {"general.architecture": "llama", "llama.block_count": 32})
    truncated = path.with_name("truncated.gguf")
    truncated.write_bytes(path.read_bytes()[:10])
    with pytest.raises(gguf.GGUFParseError):
        gguf.read_metadata(truncated)
