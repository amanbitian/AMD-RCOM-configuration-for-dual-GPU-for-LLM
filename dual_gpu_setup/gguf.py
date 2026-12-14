"""Minimal, dependency-free GGUF header reader.

Only reads the metadata key/value section of a GGUF file -- never the tensor data --
so it stays fast regardless of model file size. This exists to estimate KV-cache VRAM
cost (see orchestrator.estimate_kv_cache_gb), which needs a few architecture fields
(layer count, embedding size, head counts) that aren't available anywhere else in this
codebase; ModelConfig only ever stores a file size, never architecture details.

GGUF format reference: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md
"""

from __future__ import annotations

import os
import re
import struct
from functools import lru_cache
from pathlib import Path
from typing import Any, BinaryIO

_MAGIC = b"GGUF"
SHARD_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)
QWEN4_PLE = "per_layer_token_embd.weight"

# GGUF value type -> (struct format char, byte size)
_SCALAR_TYPES: dict[int, tuple[str, int]] = {
    0: ("B", 1),   # UINT8
    1: ("b", 1),   # INT8
    2: ("H", 2),   # UINT16
    3: ("h", 2),   # INT16
    4: ("I", 4),   # UINT32
    5: ("i", 4),   # INT32
    6: ("f", 4),   # FLOAT32
    7: ("?", 1),   # BOOL
    10: ("Q", 8),  # UINT64
    11: ("q", 8),  # INT64
    12: ("d", 8),  # FLOAT64
}
_STRING_TYPE = 8
_ARRAY_TYPE = 9


class GGUFParseError(RuntimeError):
    pass


def _read_u32(f: BinaryIO) -> int:
    raw = f.read(4)
    if len(raw) != 4:
        raise GGUFParseError("Unexpected end of file while reading a uint32.")
    return struct.unpack("<I", raw)[0]


def _read_u64(f: BinaryIO) -> int:
    raw = f.read(8)
    if len(raw) != 8:
        raise GGUFParseError("Unexpected end of file while reading a uint64.")
    return struct.unpack("<Q", raw)[0]


def _read_value(f: BinaryIO, value_type: int) -> Any:
    """Fully decode a value -- used only for keys we actually care about."""
    if value_type == _STRING_TYPE:
        length = _read_u64(f)
        return f.read(length).decode("utf-8", errors="replace")
    if value_type == _ARRAY_TYPE:
        element_type = _read_u32(f)
        count = _read_u64(f)
        return [_read_value(f, element_type) for _ in range(count)]
    scalar = _SCALAR_TYPES.get(value_type)
    if scalar is None:
        raise GGUFParseError(f"Unsupported GGUF value type: {value_type}")
    fmt, size = scalar
    raw = f.read(size)
    if len(raw) != size:
        raise GGUFParseError("Unexpected end of file while reading a scalar value.")
    return struct.unpack("<" + fmt, raw)[0]


def _skip_value(f: BinaryIO, value_type: int) -> None:
    """Advance past a value without materializing it (tokenizer vocab arrays can hold
    100k+ strings; we only ever need a handful of scalar architecture fields)."""
    if value_type == _STRING_TYPE:
        length = _read_u64(f)
        f.seek(length, 1)
        return
    if value_type == _ARRAY_TYPE:
        element_type = _read_u32(f)
        count = _read_u64(f)
        if element_type in _SCALAR_TYPES:
            f.seek(_SCALAR_TYPES[element_type][1] * count, 1)
        else:
            for _ in range(count):
                _skip_value(f, element_type)
        return
    scalar = _SCALAR_TYPES.get(value_type)
    if scalar is None:
        raise GGUFParseError(f"Unsupported GGUF value type: {value_type}")
    f.seek(scalar[1], 1)


def read_metadata(path: Path, wanted_keys: set[str] | None = None, *, skip_tokenizer: bool = False) -> dict[str, Any]:
    """Read the GGUF metadata key/value section.

    When `wanted_keys` is given, only those keys are decoded into the result; every
    other key is skipped (still correctly, just without allocating its value) so this
    stays fast even on models with huge tokenizer vocabularies. `skip_tokenizer`
    excludes the tokenizer section when only architecture fields are needed.
    Stops right after the metadata section, before tensor info and data.

    Partial reads are remembered until the file changes: stepping over a tokenizer takes a noticeable fraction of a
    second, and one load decision asks for the same few fields many times.
    """
    if wanted_keys is None and not skip_tokenizer:
        return _read_metadata(path, None, False)
    stat = os.stat(path)
    return dict(_remembered_metadata(str(path), stat.st_size, stat.st_mtime_ns,
                                     None if wanted_keys is None else frozenset(wanted_keys), skip_tokenizer))


@lru_cache(maxsize=512)
def _remembered_metadata(path: str, size: int, mtime_ns: int, wanted_keys: frozenset[str] | None,
                         skip_tokenizer: bool) -> dict[str, Any]:
    return _read_metadata(path, wanted_keys, skip_tokenizer)


def _read_metadata(path: str | Path, wanted_keys: frozenset[str] | None, skip_tokenizer: bool) -> dict[str, Any]:
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != _MAGIC:
            raise GGUFParseError(f"Not a GGUF file (bad magic {magic!r}): {path}")
        version = _read_u32(f)
        if version < 2:
            raise GGUFParseError(f"Unsupported GGUF version {version}: {path}")
        _tensor_count = _read_u64(f)
        kv_count = _read_u64(f)
        metadata: dict[str, Any] = {}
        for _ in range(kv_count):
            key = _read_value(f, _STRING_TYPE)
            value_type = _read_u32(f)
            if (wanted_keys is None or key in wanted_keys) and not (skip_tokenizer and key.startswith("tokenizer.")):
                metadata[key] = _read_value(f, value_type)
            else:
                _skip_value(f, value_type)
        return metadata


def model_shards(path: Path) -> list[Path]:
    """Return the expected files for a numbered GGUF, in llama.cpp load order."""
    match = SHARD_RE.search(path.name)
    if not match:
        return [path]
    total = int(match[2])
    return [path.with_name(f"{path.name[:match.start()]}-{index:05d}-of-{match[2]}{path.suffix}")
            for index in range(1, total + 1)]


def model_file_error(path: Path) -> str | None:
    shards = model_shards(path)
    if not shards or path != shards[0]:
        return f"Select the first GGUF shard for {path.name}."
    for shard in shards:
        if not shard.is_file():
            return f"Model file does not exist: {shard}"
    return None


def _tensor_directory(path: Path) -> tuple[dict[str, int], int]:
    """Read tensor names and their storage offsets without reading weights."""
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != _MAGIC:
            raise GGUFParseError(f"Not a GGUF file (bad magic {magic!r}): {path}")
        version = _read_u32(f)
        if version < 2:
            raise GGUFParseError(f"Unsupported GGUF version {version}: {path}")
        tensor_count = _read_u64(f)
        kv_count = _read_u64(f)
        alignment = 32
        for _ in range(kv_count):
            key = _read_value(f, _STRING_TYPE)
            value_type = _read_u32(f)
            if key == "general.alignment":
                alignment = _read_value(f, value_type)
            else:
                _skip_value(f, value_type)

        offsets: dict[str, int] = {}
        for _ in range(tensor_count):
            name = _read_value(f, _STRING_TYPE)
            dimension_count = _read_u32(f)
            for _ in range(dimension_count):
                _read_u64(f)
            _read_u32(f)  # tensor type
            offsets[name] = _read_u64(f)
        if not isinstance(alignment, int) or alignment <= 0:
            raise GGUFParseError(f"Invalid GGUF alignment: {alignment}")
        data_start = (f.tell() + alignment - 1) // alignment * alignment
        return offsets, data_start


def tensor_names(path: Path) -> list[str]:
    return list(_tensor_directory(path)[0])


def has_embedded_mtp(path: Path) -> bool:
    """Qwen GGUFs expose their embedded MTP prediction head as `*.nextn.*` tensors."""
    return any(".nextn." in name.lower() for shard in model_shards(path) for name in tensor_names(shard))


@lru_cache(maxsize=128)
def _is_qwen4(path: Path, size: int, mtime_ns: int) -> bool:
    # The qwen4exp architecture also identifies Qwen3.8 Flash Next.
    return read_metadata(path, {"tokenizer.ggml.pre"}).get("tokenizer.ggml.pre") == "qwen4"


def is_qwen4(path: Path) -> bool:
    try:
        stat = path.stat()
        return _is_qwen4(path, stat.st_size, stat.st_mtime_ns)
    except (OSError, GGUFParseError, ValueError):
        return False


@lru_cache(maxsize=128)
def _ple_storage_bytes(path: Path, size: int, mtime_ns: int) -> int:
    offsets, data_start = _tensor_directory(path)
    start = offsets.get(QWEN4_PLE)
    if start is None:
        return 0
    data_size = size - data_start
    end = min((offset for offset in offsets.values() if offset > start), default=data_size)
    return end - start if start < end <= data_size else 0


def qwen4_ple_bytes(path: Path) -> int:
    """Padded size of Qwen 4's host-side n-gram tensor, including in a separate numbered shard."""
    if not is_qwen4(path):
        return 0
    try:
        for shard in model_shards(path):
            stat = shard.stat()
            size = _ple_storage_bytes(shard, stat.st_size, stat.st_mtime_ns)
            if size:
                return size
    except (OSError, GGUFParseError, ValueError):
        pass
    return 0


_FINGERPRINTS: dict[tuple[str, int, int], str] = {}


def fingerprint(path: str | Path | None) -> str | None:
    """Identity of a model file that does not depend on where it lives: `<size>-<sha256 of the first, middle and
    last MiB>`. Windows and Linux see the same GGUF under different paths; matching on this keeps their run
    history comparable. Cached per (path, size, mtime) so the hot path reads each file once."""
    if not path:
        return None
    import hashlib
    import os

    try:
        stat = os.stat(path)
        key = (str(path), stat.st_size, stat.st_mtime_ns)
        if key in _FINGERPRINTS:
            return _FINGERPRINTS[key]
        digest, chunk = hashlib.sha256(), 1024 * 1024
        with open(path, "rb") as handle:
            for offset in sorted({0, max(0, stat.st_size // 2 - chunk // 2), max(0, stat.st_size - chunk)}):
                handle.seek(offset)
                digest.update(handle.read(chunk))
        value = f"{stat.st_size}-{digest.hexdigest()[:32]}"
    except OSError:
        return None
    _FINGERPRINTS[key] = value
    return value
