from __future__ import annotations

import json
import math
import threading
import time
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

from dual_gpu_setup import gguf
from dual_gpu_setup.config import AppConfig, LaneConfig, ModelConfig
from dual_gpu_setup.host_info import os_info
from dual_gpu_setup.lmstudio import model_size_gb, resolve_model_path
from dual_gpu_setup.server import LlamaServerProcess, warn_if_spilling
from dual_gpu_setup.tasks import TaskFailure, run_tasks_for_model


@dataclass(slots=True)
class PreparedModel:
    source: ModelConfig
    name: str
    path: Path
    size_gb: float
    ple_gb: float = 0.0

    @property
    def gpu_size_gb(self) -> float:
        return max(0.0, self.size_gb - self.ple_gb)


class SharedQueue:
    def __init__(self, models: list[PreparedModel]):
        self._models = list(sorted(models, key=lambda item: item.gpu_size_gb))
        self._lock = threading.Lock()

    def pull_largest(self, max_gb: float, lane_key: str) -> PreparedModel | None:
        with self._lock:
            for index in range(len(self._models) - 1, -1, -1):
                model = self._models[index]
                if model.source.pin_lane and model.source.pin_lane != lane_key:
                    continue
                if model.gpu_size_gb <= max_gb:
                    return self._models.pop(index)
        return None

    def pull_smallest(self, max_gb: float, lane_key: str) -> PreparedModel | None:
        with self._lock:
            for index, model in enumerate(self._models):
                if model.source.pin_lane and model.source.pin_lane != lane_key:
                    continue
                if model.gpu_size_gb <= max_gb:
                    return self._models.pop(index)
            return None

    @property
    def remaining(self) -> list[PreparedModel]:
        with self._lock:
            return list(self._models)


def lane_capacity_gb(config: AppConfig, lane: LaneConfig) -> float:
    return lane.vram_gb * config.policy.vram_safety_fraction


def ctx_for(config: AppConfig, model_size: float, lane_vram_gb: float) -> int:
    headroom = lane_vram_gb * config.policy.vram_safety_fraction - model_size
    if headroom >= config.policy.ctx_max_headroom_gb:
        return config.policy.ctx_max
    if headroom >= config.policy.ctx_mid_headroom_gb:
        return config.policy.ctx_mid
    return config.policy.ctx_min


def resolve_context_window(
    config: AppConfig,
    baseline_context: int,
    input_tokens: int | None = None,
    max_output_tokens: int | None = None,
) -> int:
    """Ensure the server-allocated context window can actually hold a request.

    `baseline_context` is whatever context size deploy-time already picked (an
    explicit request, a model default, or `ctx_for`'s VRAM-headroom guess).
    When the caller also knows the real token budget for the requests it plans
    to send, bump the context up to cover it: input_tokens + max_output_tokens
    + policy.safety_tokens <= effective_context_window. Raises ValueError if
    that requirement exceeds policy.ctx_max -- no amount of auto-sizing can
    close that gap; the caller must shrink the prompt/output or raise ctx_max.
    """
    if input_tokens is None or max_output_tokens is None:
        return baseline_context
    if input_tokens < 0 or max_output_tokens < 0:
        raise ValueError("input_tokens and max_output_tokens must be non-negative.")
    required = input_tokens + max_output_tokens + config.policy.safety_tokens
    effective = max(baseline_context, required)
    if effective > config.policy.ctx_max:
        raise ValueError(
            f"Required context {required} tokens (input {input_tokens} + output "
            f"{max_output_tokens} + safety {config.policy.safety_tokens}) exceeds "
            f"policy ctx_max={config.policy.ctx_max}. Reduce prompt/output size or "
            "raise policy.ctx_max."
        )
    return effective


# Bytes per cached element for llama.cpp's --cache-type-k / --cache-type-v (block size and header included).
CACHE_TYPE_BYTES = {"f32": 4.0, "f16": 2.0, "bf16": 2.0, "q8_0": 34 / 32, "q5_1": 24 / 32, "q5_0": 22 / 32,
                    "q4_1": 20 / 32, "q4_0": 18 / 32, "iq4_nl": 18 / 32}


def cache_types_from_args(*arg_lists: list[str] | None) -> tuple[str, str]:
    """(K type, V type) a llama-server command line will use: the last `--cache-type-k/-ctk` and
    `--cache-type-v/-ctv` found in the given argument lists (model first, lane last wins); f16 when absent.
    An unknown type is treated as f16, the llama.cpp default, which can only over-estimate."""
    k = v = "f16"
    for args in arg_lists:
        args = [str(a) for a in (args or [])]
        for index, arg in enumerate(args[:-1]):
            if arg in ("--cache-type-k", "-ctk"):
                k = args[index + 1].lower()
            elif arg in ("--cache-type-v", "-ctv"):
                v = args[index + 1].lower()
    return (k if k in CACHE_TYPE_BYTES else "f16"), (v if v in CACHE_TYPE_BYTES else "f16")


def offloaded_weights_gb(model_path: Path, size_gb: float, *arg_lists: list[str] | None, gpu_layers: int | None = None) -> float:
    """Weights that stay in system RAM instead of VRAM: `--cpu-moe` / `--n-cpu-moe N` keep the expert tensors of
    N (or all) layers on the CPU, and `-ngl N` below the layer count keeps whole layers there. The capacity check
    also excludes Qwen 4's host-side n-gram table. If the layer count is unknown, only the known size of
    that table can be excluded."""
    args: list[str] = [str(a) for lst in arg_lists for a in (lst or [])]
    # Qwen 4's n-gram table is read on the host. Explicit tensor or GGUF shard
    # overrides can change placement, so leave the full size in the budget for them.
    ple_gb = 0.0
    if not {"--override-tensor", "-ot", "--shard", "--ple"} & set(args):
        ple_gb = min(size_gb, gguf.qwen4_ple_bytes(model_path) / 1024**3)
    if not {"--cpu-moe", "--n-cpu-moe", "-ngl", "--n-gpu-layers", "--gpu-layers"} & set(args) and gpu_layers is None:
        return ple_gb
    try:
        meta = gguf.read_metadata(model_path, skip_tokenizer=True)
    except (OSError, gguf.GGUFParseError):
        return ple_gb
    arch = meta.get("general.architecture")
    layers = meta.get(f"{arch}.block_count") if arch else None
    if not layers:
        return ple_gb
    moe_layers = 0
    for index, arg in enumerate(args):
        if arg == "--cpu-moe":
            moe_layers = layers
        elif arg == "--n-cpu-moe" and index + 1 < len(args):
            try:
                moe_layers = max(0, min(layers, int(args[index + 1])))
            except ValueError:
                pass
    expert_share = 0.9 if meta.get(f"{arch}.expert_count") else 0.0  # experts are most of an MoE model's bytes
    offloaded = (size_gb - ple_gb) * expert_share * moe_layers / layers + ple_gb
    ngl = gpu_layers
    for index, arg in enumerate(args[:-1]):
        if arg in ("-ngl", "--n-gpu-layers", "--gpu-layers"):
            try:
                ngl = int(args[index + 1])
            except ValueError:
                pass
    if ngl is not None and 0 <= ngl < layers:
        offloaded += (size_gb - offloaded) * (1 - ngl / layers)
    return max(0.0, min(size_gb, offloaded))


PLACEMENT_FLAGS = {"--cpu-moe", "--n-cpu-moe", "-ngl", "--n-gpu-layers", "--gpu-layers", "--override-tensor", "-ot",
                   "--shard", "--ple"}


def offload_to_ram(model: ModelConfig, path: Path, size_gb: float, excess_gb: float, *arg_lists: list[str] | None) -> ModelConfig | None:
    """`model`, set to keep at least `excess_gb` of its weights in system RAM; None when that cannot be done. A model
    made of experts keeps those in RAM, which costs the least speed; any other keeps whole layers there."""
    if PLACEMENT_FLAGS & {str(a) for lst in (*arg_lists, model.extra_args) for a in (lst or [])} or model.gpu_layers is not None:
        return None  # placed by hand
    try:
        meta = gguf.read_metadata(path, skip_tokenizer=True)
    except (OSError, gguf.GGUFParseError, ValueError):
        return None
    arch = meta.get("general.architecture")
    layers = meta.get(f"{arch}.block_count")
    if not isinstance(layers, int) or layers < 1:
        return None
    experts = bool(meta.get(f"{arch}.expert_count"))

    def placed(count: int) -> ModelConfig:
        return (replace(model, extra_args=[*model.extra_args, "--n-cpu-moe", str(count)]) if experts
                else replace(model, gpu_layers=layers - count))

    already = offloaded_weights_gb(path, size_gb, *arg_lists, model.extra_args)

    def moved(count: int) -> float:
        option = placed(count)
        return offloaded_weights_gb(path, size_gb, *arg_lists, option.extra_args, gpu_layers=option.gpu_layers) - already

    most = moved(layers)
    if most <= 0 or excess_gb > most:
        return None
    count = min(layers, math.ceil(excess_gb / most * layers))
    return replace(placed(count), offload_gb=round(moved(count), 2))


def estimate_kv_cache_gb(model_path: Path, context_size: int, cache_type_k: str = "f16",
                         cache_type_v: str = "f16") -> tuple[float | None, str]:
    """Best-effort KV-cache VRAM estimate from a model's own GGUF architecture metadata.

    Returns (estimate_gb, note). `estimate_gb` is None when the architecture has a feature
    this estimator isn't confident modeling -- a hybrid state-space/attention design (KV
    cache doesn't scale with context the same way for those), a sliding-window attention
    scheme with no explicit per-layer pattern in the file (the local/global layer ratio is
    then unknown), or missing required fields. Callers should skip the strict VRAM check
    rather than trust a guess in that case; `note` explains why.

    Uses the standard transformer KV-cache formula (2 tensors x heads x head_dim x bytes x
    context, summed per layer), assuming llama.cpp's fp16 KV cache default. When a model
    does expose a per-layer sliding-window pattern (checked against real Gemma-family GGUF
    files while building this), layers flagged as using the local/sliding window are capped
    at that window instead of the full context -- getting the pattern's polarity backward
    only makes the estimate less precise, never lower than the true value, since it can only
    ever reduce from the full-context baseline for a subset of layers.
    """
    try:
        meta = gguf.read_metadata(model_path, skip_tokenizer=True)
    except (OSError, gguf.GGUFParseError) as exc:
        return None, f"could not read GGUF metadata: {exc}"

    arch = meta.get("general.architecture")
    if not arch:
        return None, "GGUF metadata has no general.architecture key"
    if any(key.startswith(f"{arch}.ssm.") for key in meta):
        return None, f"'{arch}' is a hybrid state-space architecture; KV-cache size doesn't scale with context the same way"

    n_layers = meta.get(f"{arch}.block_count")
    n_head = meta.get(f"{arch}.attention.head_count")
    n_embd = meta.get(f"{arch}.embedding_length")
    if n_layers is None or n_head is None or n_embd is None:
        return None, f"'{arch}' is missing block_count/head_count/embedding_length metadata"

    n_head_kv = meta.get(f"{arch}.attention.head_count_kv", n_head)
    key_length = meta.get(f"{arch}.attention.key_length")
    value_length = meta.get(f"{arch}.attention.value_length")
    if key_length is None or value_length is None:
        if n_head == 0 or n_embd % n_head != 0:
            return None, f"'{arch}' head dimension is ambiguous (no key_length/value_length, and embedding_length isn't divisible by head_count)"
        key_length = value_length = n_embd // n_head

    kv_heads_per_layer = n_head_kv if isinstance(n_head_kv, list) else [n_head_kv] * n_layers
    if len(kv_heads_per_layer) != n_layers:
        return None, f"'{arch}' head_count_kv array length does not match block_count"

    sliding_window = meta.get(f"{arch}.attention.sliding_window")
    pattern = meta.get(f"{arch}.attention.sliding_window_pattern")
    if not (sliding_window and isinstance(pattern, list) and len(pattern) == n_layers):
        pattern = None  # no usable per-layer pattern -- treat every layer as full context

    bytes_k = CACHE_TYPE_BYTES.get(cache_type_k, 2.0)  # llama.cpp's default is an fp16 cache
    bytes_v = CACHE_TYPE_BYTES.get(cache_type_v, 2.0)
    total_bytes = 0.0
    for index in range(n_layers):
        effective_ctx = context_size
        if pattern is not None and pattern[index]:
            effective_ctx = min(context_size, sliding_window)
        total_bytes += kv_heads_per_layer[index] * (bytes_k * key_length + bytes_v * value_length) * effective_ctx
    return total_bytes / 1024**3, "ok"


def prepare_models(config: AppConfig) -> tuple[list[PreparedModel], list[PreparedModel]]:
    single_gpu: list[PreparedModel] = []
    multi_gpu: list[PreparedModel] = []
    for model in config.models:
        path = resolve_model_path(config, model)
        prepared = PreparedModel(
            source=model,
            name=model.name,
            path=path,
            size_gb=model_size_gb(config, model),
            ple_gb=gguf.qwen4_ple_bytes(path) / 1024**3,
        )
        if model.multi_gpu:
            multi_gpu.append(prepared)
        else:
            single_gpu.append(prepared)
    return single_gpu, multi_gpu


def suite_id(config: AppConfig) -> str:
    return f"{config.project.suite_prefix}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"


class DualGPUOrchestrator:
    def __init__(self, config: AppConfig):
        self.config = config
        self.summary_lock = threading.Lock()

    def run(self, dry_run: bool = False) -> dict:
        single_gpu, multi_gpu = prepare_models(self.config)
        lanes = sorted(self.config.lanes, key=lambda item: item.vram_gb, reverse=True)
        big_lane, small_lane = lanes[0], lanes[1]
        queue = SharedQueue([model for model in single_gpu if self._fits_any_lane(model)])
        skipped = [model for model in single_gpu if not self._fits_any_lane(model)]
        summary = {
            "suite_id": suite_id(self.config),
            "started_at": datetime.now().isoformat(timespec="seconds"),
            "project": self.config.project.name,
            "host_os": os_info(),
            "dry_run": dry_run,
            "completed": [],
            "failed_loads": [],
            "task_failures": [],
            "skipped": [{"model": model.name, "reason": "does not fit on either single GPU lane"} for model in skipped],
            "multi_gpu": [model.name for model in multi_gpu],
        }
        run_dir = Path(self.config.base_dir / self.config.project.log_dir / summary["suite_id"]).resolve()
        run_dir.mkdir(parents=True, exist_ok=True)
        self._write_summary(run_dir, summary)

        if dry_run:
            summary["planned_single_gpu_models"] = [model.name for model in queue.remaining]
            self._write_summary(run_dir, summary)
            return summary

        if self.config.project.cleanup_ports_on_start:
            for lane in lanes:
                LlamaServerProcess.kill_orphan_on_port(lane.port)

        workers = [
            threading.Thread(
                target=self._lane_worker,
                kwargs={
                    "lane": big_lane,
                    "queue": queue,
                    "pull_largest": True,
                    "run_dir": run_dir,
                    "summary": summary,
                },
                name=f"lane-{big_lane.key}",
            ),
            threading.Thread(
                target=self._lane_worker,
                kwargs={
                    "lane": small_lane,
                    "queue": queue,
                    "pull_largest": False,
                    "run_dir": run_dir,
                    "summary": summary,
                },
                name=f"lane-{small_lane.key}",
            ),
        ]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join()

        for model in multi_gpu:
            self._run_multi_gpu_model(model, lanes, run_dir, summary)

        summary["finished_at"] = datetime.now().isoformat(timespec="seconds")
        self._write_summary(run_dir, summary)
        return summary

    def _fits_any_lane(self, model: PreparedModel) -> bool:
        for lane in self.config.lanes:
            if model.source.pin_lane and model.source.pin_lane != lane.key:
                continue
            if model.gpu_size_gb <= lane_capacity_gb(self.config, lane):
                return True
        return False

    def _lane_worker(
        self,
        lane: LaneConfig,
        queue: SharedQueue,
        pull_largest: bool,
        run_dir: Path,
        summary: dict,
    ) -> None:
        max_gb = lane_capacity_gb(self.config, lane)
        while True:
            model = queue.pull_largest(max_gb, lane.key) if pull_largest else queue.pull_smallest(max_gb, lane.key)
            if model is None:
                return
            self._run_model(model, lane, run_dir, summary)

    def _run_model(self, model: PreparedModel, lane: LaneConfig, run_dir: Path, summary: dict) -> None:
        ctx = model.source.ctx_size or ctx_for(self.config, model.gpu_size_gb, lane.vram_gb)
        print(f"[{lane.key}] loading {model.name} ({model.size_gb:.2f} GB, ctx={ctx})")
        process = LlamaServerProcess.for_single_lane(
            config=self.config,
            lane=lane,
            model=model.source,
            model_path=model.path,
            ctx_size=ctx,
            run_dir=run_dir,
        )
        load_started = time.time()
        try:
            process.start()
        except Exception as exc:  # noqa: BLE001
            print(f"[{lane.key}] failed to load {model.name}: {exc}")
            with self.summary_lock:
                summary["failed_loads"].append({"model": model.name, "lane": lane.key, "error": str(exc)})
                self._write_summary(run_dir, summary)
            return

        effective_ctx = process.actual_ctx()
        placement = warn_if_spilling(process.pid, model.name, lane.display)
        metadata = {
            "model": model.name,
            "lane": lane.key,
            "display": lane.display,
            "device": process.device,
            "ctx_requested": ctx,
            "ctx_actual": effective_ctx,
            "size_gb": model.size_gb,
            "load_seconds": round(time.time() - load_started, 1),
            "runtime": process.runtime().public(),
            "vram": {
                "dedicated_gb": round(placement[0], 2) if placement else None,
                "shared_gb": round(placement[1], 2) if placement else None,
            },
        }
        model_dir = run_dir / model.name.replace(" ", "_")
        model_dir.mkdir(parents=True, exist_ok=True)
        (model_dir / "load.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        try:
            run_tasks_for_model(
                config=self.config,
                lane=lane,
                model=model.source,
                model_size_gb=model.size_gb,
                base_url=process.base_url,
                suite_id=summary["suite_id"],
                run_dir=model_dir,
                actual_ctx=effective_ctx,
                device=process.device,
            )
            with self.summary_lock:
                summary["completed"].append({"model": model.name, "lane": lane.key, "mode": "single"})
                self._write_summary(run_dir, summary)
        except TaskFailure as exc:
            with self.summary_lock:
                summary["task_failures"].append({"model": model.name, "lane": lane.key, "error": str(exc)})
                self._write_summary(run_dir, summary)
        finally:
            process.stop()

    def _run_multi_gpu_model(self, model: PreparedModel, lanes: list[LaneConfig], run_dir: Path, summary: dict) -> None:
        ctx = model.source.ctx_size or ctx_for(self.config, model.gpu_size_gb, sum(lane.vram_gb for lane in lanes))
        print(f"[multi] loading {model.name} across {', '.join(lane.key for lane in lanes)} (ctx={ctx})")
        try:
            process = LlamaServerProcess.for_multi_gpu(
                config=self.config,
                lanes=lanes,
                model=model.source,
                model_path=model.path,
                ctx_size=ctx,
                run_dir=run_dir,
            )
            process.start()
        except (Exception, SystemExit) as exc:  # noqa: BLE001
            print(f"[multi] failed to load {model.name}: {exc}")
            with self.summary_lock:
                summary["failed_loads"].append({"model": model.name, "lane": "multi", "error": str(exc)})
                self._write_summary(run_dir, summary)
            return

        effective_ctx = process.actual_ctx()
        placement = warn_if_spilling(process.pid, model.name, "multi")
        model_dir = run_dir / model.name.replace(" ", "_")
        model_dir.mkdir(parents=True, exist_ok=True)
        metadata = {
            "model": model.name,
            "lane": "multi",
            "device": process.device,
            "ctx_requested": ctx,
            "ctx_actual": effective_ctx,
            "size_gb": model.size_gb,
            "runtime": process.runtime().public(),
            "split_canary": getattr(process, "split_canary_result", None),
            "vram": {
                "dedicated_gb": round(placement[0], 2) if placement else None,
                "shared_gb": round(placement[1], 2) if placement else None,
            },
        }
        (model_dir / "load.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        try:
            run_tasks_for_model(
                config=self.config,
                lane=lanes[0],
                model=model.source,
                model_size_gb=model.size_gb,
                base_url=process.base_url,
                suite_id=summary["suite_id"],
                run_dir=model_dir,
                actual_ctx=effective_ctx,
                device=process.device,
            )
            with self.summary_lock:
                summary["completed"].append({"model": model.name, "lane": "multi", "mode": "multi"})
                self._write_summary(run_dir, summary)
        except TaskFailure as exc:
            with self.summary_lock:
                summary["task_failures"].append({"model": model.name, "lane": "multi", "error": str(exc)})
                self._write_summary(run_dir, summary)
        finally:
            process.stop()

    def _write_summary(self, run_dir: Path, summary: dict) -> None:
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
