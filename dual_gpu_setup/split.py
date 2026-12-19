"""Memory and launch settings shared by the load planner and split servers."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, replace
from pathlib import Path

from dual_gpu_setup import load_plan
from dual_gpu_setup.config import AppConfig, LaneConfig, ModelConfig
from dual_gpu_setup.lmstudio import lane_free_vram_gb, model_size_gb, resolve_model_path
from dual_gpu_setup.orchestrator import (
    cache_types_from_args, estimate_kv_cache_gb, lane_capacity_gb, offloaded_weights_gb,
)


@dataclass(frozen=True)
class SplitPlacement:
    lanes: tuple[LaneConfig, ...]
    ratios: tuple[float, ...]
    weights: dict[str, float]
    cache: dict[str, float]
    required: dict[str, float]

    @property
    def argument(self) -> str:
        return ",".join(str(ratio) for ratio in self.ratios)


def plan_split(config: AppConfig, lanes: list[LaneConfig], model: ModelConfig, path: Path,
               context: int, *, validate: bool = True) -> SplitPlacement:
    if validate and not path.is_file():
        raise ValueError(f"The GGUF file for {model.name} is unavailable.")
    ordered = tuple(sorted(lanes, key=lambda lane: lane.vram_gb, reverse=True))
    if len(ordered) != 2 or len({lane.backend for lane in ordered}) != 1:
        raise ValueError("A split requires two lanes with the same backend.")
    # The estimates below describe layer placement. Keep launch arguments in that mode and
    # reject options that would give the server different devices or a different footprint.
    split_flag = {"--tensor-split", "-ts"}
    mode_flag = {"--split-mode", "-sm"}
    fixed_flags = {
        "--device", "-dev", "--ctx-size", "-c", "--gpu-layers", "-ngl", "--n-gpu-layers",
        "--model", "-m", "--model-draft", "-md", "--spec-draft-model", "--spec-draft-device",
        "--device-draft", "--fit", "-fit", "--main-gpu", "-mg", "--override-tensor", "-ot",
        "--host", "--port", "--mmproj", "--mmproj-url", "--hf-repo", "-hf",
    }
    explicit = model.tensor_split
    for index, arg in enumerate(model.extra_args):
        flag, equals, inline = arg.partition("=")
        if flag in fixed_flags:
            raise ValueError(f"{flag} cannot override split placement settings in extra_args.")
        if flag in split_flag | mode_flag:
            value = inline if equals else next(iter(model.extra_args[index + 1:index + 2]), "")
            if flag in mode_flag and value != "layer":
                raise ValueError("Validated split placement supports --split-mode layer.")
            if flag in split_flag:
                if equals or not value:
                    raise ValueError("Set tensor_split or pass --tensor-split followed by two ratios.")
                explicit = value
    try:
        ratios = tuple(float(value) for value in explicit.split(",")) if explicit else tuple(lane.vram_gb for lane in ordered)
    except ValueError as exc:
        raise ValueError("tensor_split must contain two finite positive numbers.") from exc
    if len(ratios) != len(ordered) or any(not math.isfinite(value) or value <= 0 for value in ratios) \
            or not math.isfinite(sum(ratios)):
        raise ValueError("tensor_split must contain two finite positive numbers.")
    shares = tuple(ratio / sum(ratios) for ratio in ratios)
    if any(share <= 0 for share in shares):
        raise ValueError("Both GPUs must receive a positive split share.")
    layers = model.gpu_layers if model.gpu_layers is not None else config.policy.gpu_layers
    if layers <= 0:
        raise ValueError("A split requires GPU-offloaded layers on both cards.")
    size = model_size_gb(config, model)
    offloaded = offloaded_weights_gb(path, size, model.extra_args, gpu_layers=layers)
    target_weights = max(0.0, size - offloaded)
    cache_flags = [flag for flag in model.extra_args if flag in {"--no-kv-offload", "-nkvo", "--kv-offload", "-kvo"}]
    cpu_cache = bool(cache_flags and cache_flags[-1] in {"--no-kv-offload", "-nkvo"})
    types = cache_types_from_args(model.extra_args)
    kv = 0.0 if cpu_cache else estimate_kv_cache_gb(path, context, *types)[0]
    if kv is None:
        kv = load_plan.context_gb(load_plan.read(path), context, *types)
    if validate and kv is None:
        raise ValueError(f"Cannot estimate the GPU KV cache for {model.name}. Use a model with supported GGUF "
                         "metadata or explicitly place the cache in RAM with --no-kv-offload.")
    draft_weights, draft_kv = 0.0, 0.0
    if model.draft_model:
        draft = replace(model, path=model.draft_model, size_gb=0.0)
        draft_path = resolve_model_path(config, draft, draft=True)
        draft_weights = model_size_gb(config, replace(draft, path=str(draft_path)))
        estimate = estimate_kv_cache_gb(draft_path, context)[0]
        if validate and estimate is None:
            raise ValueError("Cannot estimate the draft model's KV cache for the split.")
        draft_kv = estimate or 0.0
    weights = {lane.key: target_weights * share for lane, share in zip(ordered, shares)}
    cache = {lane.key: (kv or 0.0) * share for lane, share in zip(ordered, shares)}
    # The runtime can place draft buffers asymmetrically. Reserve their full estimated footprint
    # on each card until the runtime exposes its per-device draft allocation.
    required = {lane.key: weights[lane.key] + cache[lane.key] + draft_weights + draft_kv
                + config.policy.vram_headroom_gb for lane in ordered}
    if validate:
        for lane in ordered:
            capacity = lane_capacity_gb(config, lane)
            if required[lane.key] > capacity:
                raise ValueError(f"{model.name} needs {required[lane.key]:.2f} GB on {lane.key}, "
                                 f"which has a safe budget of {capacity:.2f} GB including weights, KV cache and headroom. "
                                 "Change the split ratio or lower the context window.")
    return SplitPlacement(ordered, ratios, weights, cache, required)


def split_free_vram(config: AppConfig, placement: SplitPlacement, wait_seconds: float = 0.0) -> None:
    deadline = time.monotonic() + wait_seconds
    while True:
        try:
            free = lane_free_vram_gb(config, list(placement.lanes))
        except (Exception, SystemExit) as exc:
            raise RuntimeError(f"Cannot verify free VRAM for the split: {exc}") from exc
        missing = placement.required.keys() - free.keys()
        if missing:
            raise RuntimeError(f"Cannot verify free VRAM on {', '.join(sorted(missing))}.")
        short = [f"{key} needs {need:.2f} GB, {free[key]:.2f} GB free"
                 for key, need in placement.required.items() if free[key] < need]
        if not short:
            return
        if time.monotonic() >= deadline:
            raise RuntimeError("Insufficient free VRAM for the split: " + ", ".join(short))
        time.sleep(1)
