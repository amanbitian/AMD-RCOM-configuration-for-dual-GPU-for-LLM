"""What loading a model with a given context window would take, GPU by GPU, before anything is loaded.

The numbers are for showing a person. They cover hybrid (state-space + attention) models, which
`estimate_kv_cache_gb` declines on purpose because it decides whether a load is refused."""
from __future__ import annotations

from pathlib import Path

from dual_gpu_setup import gguf
from dual_gpu_setup.orchestrator import CACHE_TYPE_BYTES

GIB = 1024**3
SWA_UBATCH = 512  # llama.cpp keeps a sliding window plus one batch
# Layer patterns these architectures leave out of the file: every Nth layer sees the full context.
SWA_FULL_EVERY = {"gemma2": 2, "gemma3": 6, "gpt-oss": 2}
HYBRID_FULL_EVERY = {"qwen3next": 4}


def layer_windows(meta: dict) -> list[tuple[int, bool]] | None:
    """(key/value heads, uses a sliding window) for each layer that caches the context; None when the file does not
    say enough."""
    arch = meta.get("general.architecture")
    get = lambda key, default=None: meta.get(f"{arch}.{key}", default)  # noqa: E731
    layers, heads = get("block_count"), get("attention.head_count")
    if not arch or not layers or not heads:
        return None
    cached = get("attention.head_count_kv", heads)
    kv_heads = list(cached) if isinstance(cached, list) else [cached] * layers
    if len(kv_heads) != layers:
        return None
    recurrent = get("attention.recurrent_layers")
    interval = get("full_attention_interval") or HYBRID_FULL_EVERY.get(arch)
    hybrid = any(key.startswith(f"{arch}.ssm.") for key in meta)
    if not (isinstance(recurrent, list) and len(recurrent) == layers):
        recurrent = None
        if interval and hybrid:
            recurrent = [(index + 1) % interval != 0 for index in range(layers)]
        elif hybrid and not isinstance(cached, list):
            return None  # which layers keep the context is not stated
    pattern = get("attention.sliding_window_pattern")
    window = get("attention.sliding_window")
    every = SWA_FULL_EVERY.get(arch)
    if not window:
        pattern = None
    elif not (isinstance(pattern, list) and len(pattern) == layers):
        pattern = [(index + 1) % every != 0 for index in range(layers)] if every else None
    owned = layers - (get("attention.shared_kv_layers") or 0)  # the last layers may reuse an earlier layer's cache
    end = layers - (get("nextn_predict_layers") or 0)  # speculative layers are not loaded for plain generation
    return [(kv_heads[index], bool(pattern and pattern[index])) for index in range(min(owned, end))
            if kv_heads[index] and not (recurrent and recurrent[index])]


def context_gb(meta: dict, context: int, cache_type_k: str = "f16", cache_type_v: str = "f16",
               slots: int = 1) -> float | None:
    """GiB the context cache takes on the GPU, or None when the file does not say enough."""
    windows = layer_windows(meta)
    if windows is None:
        return None
    arch = meta["general.architecture"]
    get = lambda key, default=None: meta.get(f"{arch}.{key}", default)  # noqa: E731
    heads, width = get("attention.head_count"), get("embedding_length")
    heads = max(heads) if isinstance(heads, list) else heads
    key = get("attention.key_length") or (width // heads if width and heads else None)
    value = get("attention.value_length") or (width // heads if width and heads else None)
    if not key or not value:
        return None
    key_swa, value_swa = get("attention.key_length_swa", key), get("attention.value_length_swa", value)
    window = get("attention.sliding_window") or 0
    bytes_k, bytes_v = CACHE_TYPE_BYTES.get(cache_type_k, 2.0), CACHE_TYPE_BYTES.get(cache_type_v, 2.0)
    index_key = get("attention.indexer.key_length") or 0  # Qwen 4 keeps a small search key next to each entry
    total = 0.0
    for kv_heads, sliding in windows:
        cells = min(context, window * slots + SWA_UBATCH) if sliding else context
        k, v = (key_swa, value_swa) if sliding else (key, value)
        total += cells * (kv_heads * (k * bytes_k + v * bytes_v) + 2.0 * index_key)
    return total / GIB


def read(path: Path) -> dict:
    try:
        return gguf.read_metadata(path, skip_tokenizer=True)
    except (OSError, gguf.GGUFParseError, ValueError):
        return {}


WORKING_GB = 0.7  # what llama-server holds besides the model and its context (measured 0 to 1.1 across past loads)
TIGHT_GB = 1.0    # closer than this to full, another app opening on the GPU can push the model out
SIZES = (4096, 8192, 16384, 32768, 49152, 65536, 98304, 131072, 196608, 262144, 393216, 524288, 786432, 1048576)
STEP = 4096


def trained_context(meta: dict) -> int | None:
    value = meta.get(f"{meta.get('general.architecture')}.context_length")
    return value if isinstance(value, int) and value > 0 else None


def size_choices(trained: int | None, *extra: int) -> list[int]:
    limit = trained or SIZES[-1]
    return sorted({size for size in (*SIZES, limit, *extra) if 0 < size <= limit})


def gpu_memory(total: float, other: float, model: float, context: float, working: float = WORKING_GB) -> dict:
    """How one GPU's memory would be used, in GiB. `other` is what programs besides our own servers hold now.
    `over` is the part that does not fit, which ends up in system RAM."""
    room = max(0.0, total - other)
    need = model + context + working
    return {"total_gb": round(total, 2), "other_gb": round(min(other, total), 2), "model_gb": round(model, 2),
            "context_gb": round(context, 2), "working_gb": round(working, 2), "need_gb": round(need, 2),
            "free_gb": round(max(0.0, room - need), 2), "over_gb": round(max(0.0, need - room), 2)}


def largest(fits, limit: int) -> int | None:
    """The largest multiple of STEP up to `limit` that `fits` accepts, or None. Smaller always fits if larger does."""
    if limit >= 256 and fits(limit):
        return limit
    low, high = 1, limit // STEP
    if high < 1 or not fits(STEP):
        return None
    while high - low > 1:
        middle = (low + high) // 2
        low, high = (middle, high) if fits(middle * STEP) else (low, middle)
    return low * STEP
