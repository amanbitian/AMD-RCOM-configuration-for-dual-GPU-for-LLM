from __future__ import annotations

import re
import socket
import subprocess
import time
from dataclasses import dataclass, replace
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar
from urllib import error as urlerror
from urllib import request as urlrequest

from dual_gpu_setup.config import AppConfig, LaneConfig, ModelConfig
from dual_gpu_setup.canary import run_split_canary
from dual_gpu_setup.gguf import GGUFParseError, fingerprint, has_embedded_mtp, is_qwen4, model_file_error, model_shards, qwen4_ple_bytes
from dual_gpu_setup.hostos import get_host
from dual_gpu_setup.host_info import os_log_line
from dual_gpu_setup.lmstudio import (
    RuntimeInfo,
    backend_env,
    model_runtime_config,
    model_bytes,
    list_devices,
    resolve_device_identity,
    resolve_model_path,
    runtime_dir,
    runtime_info,
    server_binary,
)

if TYPE_CHECKING:
    from dual_gpu_setup.split import SplitPlacement

# Flags llama.cpp renamed upstream. A configured `extra_args` value is rewritten only when the
# running build lacks the old spelling and has the new one, so either build accepts the same config.
RENAMED_FLAGS: dict[str, list[str]] = {"--no-mmap": ["--load-mode", "none"]}

# Only publish inference tuning switches. Arbitrary extra_args can contain credentials.
_TUNING_VALUE_FLAGS = frozenset("""
    --gpu-layers -ngl --ctx-size -c --parallel -np --flash-attn -fa --cache-reuse
    --cache-type-k -ctk --cache-type-v -ctv --cache-ram -cram --load-mode -lm
    --lazy-mode -lzm --batch-size -b --ubatch-size -ub --threads -t --threads-batch -tb
    --split-mode -sm --tensor-split -ts --main-gpu -mg --fit -fit --n-cpu-moe
    --reasoning --reasoning-budget --reasoning-format --spec-type
    --spec-draft-n-max --draft-max --spec-draft-n-min --draft-min
    --spec-draft-p-min --draft-p-min --spec-draft-ngl --gpu-layers-draft
    --spec-draft-device --device-draft
""".split())
_TUNING_SWITCHES = {"--no-mmap", "--mmap", "--kv-unified", "--no-kv-offload", "--cpu-moe", "--no-mmproj", "--jinja"}
_DRAFT_FILE_FLAGS = {"--spec-draft-model", "--model-draft"}


def _benchmark_settings(args: list[str], backend: str, model_path: Path) -> dict[str, Any]:
    args = iter(args[1:])
    options, draft = [], []
    for arg in args:
        flag, separator, value = arg.partition("=")
        if flag in _TUNING_SWITCHES:
            options.append(arg)
        elif flag in _TUNING_VALUE_FLAGS | _DRAFT_FILE_FLAGS:
            value = value if separator else next(args, "")
            if flag in _DRAFT_FILE_FLAGS:
                draft = [fingerprint(path) for path in model_shards(Path(value))]
            else:
                options.extend([flag, value])
    return {
        "backend": backend, "launch_options": options, "draft_fingerprints": draft,
        "model_fingerprints": [fingerprint(path) for path in model_shards(model_path)],
    }


def compat_args(runtime: RuntimeInfo, args: list[str]) -> list[str]:
    out: list[str] = []
    for arg in args:
        replacement = RENAMED_FLAGS.get(arg)
        if replacement and runtime.flags and not runtime.supports(arg) and runtime.supports(replacement[0]):
            out.extend(replacement)
        else:
            out.append(arg)
    return out


def validate_model_files(config: AppConfig, model: ModelConfig, path: Path) -> None:
    if error := model_file_error(path):
        raise RuntimeError(error)
    mtp_path = path
    if model.draft_model:
        mtp_path = resolve_model_path(config, replace(model, path=model.draft_model), draft=True)
        if error := model_file_error(mtp_path):
            raise RuntimeError(f"Draft model: {error}")
    if "draft-mtp" in {part.strip() for part in model.spec_type.split(",")}:
        try:
            has_mtp = has_embedded_mtp(mtp_path)
        except (OSError, GGUFParseError, ValueError) as exc:
            raise RuntimeError(f"Could not inspect MTP tensors in {mtp_path}: {exc}") from exc
        if not has_mtp:
            raise RuntimeError(f"Model '{model.name}' enables draft-mtp but {mtp_path.name} contains no nextn tensors.")


def _port_is_free(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((host, port)) != 0


def _wait_port_free(port: int, timeout: float = 60.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if _port_is_free(port):
            return True
        time.sleep(0.5)
    return False


def gpu_process_metrics(pid: int) -> dict[str, float] | None:
    return get_host().gpu.process_metrics([pid]).get(pid)


def vram_placement(pid: int) -> tuple[float, float] | None:
    metrics = gpu_process_metrics(pid)
    if metrics is None:
        return None
    return metrics["dedicated_gb"], metrics["shared_gb"]


def warn_if_spilling(pid: int, model_name: str, lane_name: str) -> tuple[float, float] | None:
    placement = None
    for _ in range(4):
        time.sleep(4)
        placement = vram_placement(pid)
        if placement and placement[0] > 0.1:
            break
    if not placement or placement[0] <= 0.1:
        print(f"[{lane_name}] could not read GPU memory counters for {model_name}")
        return None
    dedicated, shared = placement
    if shared > 1.0 and shared > dedicated * 0.15:
        print(
            f"[{lane_name}] WARNING: {model_name} is spilling to system RAM "
            f"({dedicated:.1f} GB VRAM, {shared:.1f} GB shared)"
        )
    else:
        print(f"[{lane_name}] VRAM {dedicated:.1f} GB dedicated, {shared:.1f} GB shared")
    return placement


def _get_json(url: str, timeout: float) -> dict:
    with urlrequest.urlopen(url, timeout=timeout) as response:
        body = response.read().decode("utf-8", errors="replace")
    return json.loads(body)


# A GPU-offloaded server must hold at least this share of its weight file in VRAM. llama-server
# still reports healthy when it silently falls back to CPU (seen under host memory pressure), so
# health alone cannot prove placement.
PLACEMENT_MIN_VRAM_FRACTION = 0.5


def placement_error(dedicated_gb: float, model_bytes: int, device: str) -> str | None:
    """Return a failure message when a GPU-offloaded server is not resident on its device."""
    expected_gb = model_bytes * PLACEMENT_MIN_VRAM_FRACTION / 1024**3
    if dedicated_gb >= expected_gb:
        return None
    return (
        f"placement check failed on {device}: process holds {dedicated_gb:.2f} GB in VRAM, "
        f"expected at least {expected_gb:.2f} GB for a {model_bytes / 1024**3:.2f} GB model "
        "(weights likely fell back to CPU)"
    )


_ROCM_DEVICE = re.compile(r"^ROCm(\d+)$")


def isolated_device(config: AppConfig, backend: str, device: str) -> tuple[str, dict[str, str]]:
    """With policy `isolate_single_lane`, a ROCm lane server gets only its own GPU: HIP_VISIBLE_DEVICES=<n> makes
    the process unable to see (and so wake) the other card, and the device it is told to use becomes ROCm0, the
    first and only visible one. Returns (device, extra environment); unchanged when off or not a ROCm device."""
    match = _ROCM_DEVICE.match(device or "")
    if not getattr(config.policy, "isolate_single_lane", False) or backend != "rocm" or not match:
        return device, {}
    return "ROCm0", {"HIP_VISIBLE_DEVICES": match.group(1)}


@dataclass(slots=True)
class LlamaServerProcess:
    # Set by the service: remembers which servers it started. None = legacy behaviour (any llama-server on a
    # lane port may be stopped), which is what unit tests and library use get.
    registry: ClassVar[Any] = None
    config: AppConfig
    backend: str
    device: str
    port: int
    model: ModelConfig
    model_path: Path
    ctx_size: int
    run_dir: Path
    host: str = "127.0.0.1"
    tensor_split: str = ""
    lane_extra_args: list[str] | None = None
    # extra environment for the server process, e.g. HIP_VISIBLE_DEVICES when the other GPU is hidden from it
    extra_env: dict[str, str] | None = None
    proc: subprocess.Popen | None = None
    log_path: Path | None = None
    _log_handle: object | None = None
    _runtime: RuntimeInfo | None = None
    benchmark_settings: dict[str, Any] | None = None
    split_placement: SplitPlacement | None = None
    lane_pci: dict[str, str] | None = None
    split_canary_result: dict[str, Any] | None = None
    physical_device: str = ""

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @property
    def pid(self) -> int:
        if self.proc is None:
            raise RuntimeError("Server has not started.")
        return self.proc.pid

    @classmethod
    def for_single_lane(
        cls,
        config: AppConfig,
        lane: LaneConfig,
        model: ModelConfig,
        model_path: Path,
        ctx_size: int,
        run_dir: Path,
    ) -> "LlamaServerProcess":
        if model.brilliance_root:
            from dual_gpu_setup.brilliance import BrillianceProcess

            return BrillianceProcess.for_single_lane(config, lane, model, model_path, ctx_size, run_dir)
        overrides = {"--device", "-dev", "--device-draft", "--spec-draft-device"}
        if any(arg.partition("=")[0] in overrides for arg in [*lane.extra_args, *model.extra_args]):
            raise ValueError("Set device placement through the lane's PCI address or unique match.")
        config = model_runtime_config(config, lane.backend, model_path)
        mixed_backends = len({item.backend for item in config.lanes}) > 1
        ordinal, bus = resolve_device_identity(config, lane, require_pci=mixed_backends)
        device = ordinal
        device, extra_env = isolated_device(config, lane.backend, device)
        return cls(
            config=config,
            backend=lane.backend,
            device=device,
            port=lane.port,
            model=model,
            model_path=model_path,
            ctx_size=ctx_size,
            host=model.host or lane.host or config.project.host,
            lane_extra_args=list(lane.extra_args),
            extra_env=extra_env,
            run_dir=run_dir,
            lane_pci={lane.key: bus} if bus else None,
            physical_device=ordinal,
        )

    @classmethod
    def for_multi_gpu(
        cls,
        config: AppConfig,
        lanes: list[LaneConfig],
        model: ModelConfig,
        model_path: Path,
        ctx_size: int,
        run_dir: Path,
    ) -> "LlamaServerProcess":
        from dual_gpu_setup.split import plan_split

        if model.gpu_layers is None:
            model = replace(model, gpu_layers=config.policy.gpu_layers)
        placement = plan_split(config, lanes, model, model_path, ctx_size)
        ordered = placement.lanes
        backend = ordered[0].backend
        config = model_runtime_config(config, backend, model_path, multi=True)
        devices = list_devices(config, backend)
        identities = [resolve_device_identity(config, lane, devices, require_pci=True) for lane in ordered]
        if len({device for device, _ in identities}) != len(ordered) or len({bus for _, bus in identities}) != len(ordered):
            raise RuntimeError("Both split lanes resolve to the same physical GPU.")
        device = ",".join(device for device, _ in identities)
        placement = replace(placement, lanes=tuple(replace(lane, pci_bus=bus)
                                                   for lane, (_, bus) in zip(ordered, identities)))
        return cls(
            config=config,
            backend=backend,
            device=device,
            port=ordered[0].port,
            model=model,
            model_path=model_path,
            ctx_size=ctx_size,
            host=model.host or ordered[0].host or config.project.host,
            tensor_split=placement.argument,
            lane_extra_args=[],
            run_dir=run_dir,
            split_placement=placement,
            lane_pci={lane.key: bus for lane, (_, bus) in zip(ordered, identities)},
        )

    @staticmethod
    def kill_orphan_on_port(port: int) -> None:
        control = get_host().control
        pid = control.pid_listening_on(port)
        if pid is None:
            return
        if not control.is_llama_server(pid):
            raise RuntimeError(f"Port {port} is held by PID {pid}, which is not {control.server_binary_name}.")
        registry = LlamaServerProcess.registry
        if registry is not None and not registry.owns(pid):
            raise RuntimeError(
                f"Port {port} is held by a {control.server_binary_name} (PID {pid}) that this service did not start, so it "
                "is not stopped automatically. Stop it yourself, or use Stop on the orphan in the dashboard.")
        control.terminate_tree(pid)
        _wait_port_free(port, timeout=30)

    def runtime(self) -> RuntimeInfo:
        """The llama-server build this process runs (probed once, then reused)."""
        if self._runtime is None:
            self._runtime = runtime_info(self.config, self.backend, server_binary(self.config, self.backend))
        return self._runtime

    def warm_slot(self) -> int | None:
        """Slot id reserved for residency warm-ups, or None.

        With one serving slot, the server runs a second slot over a unified KV pool (no extra KV
        VRAM; each slot keeps the full context). Real requests are pinned to slot 0, so a warm-up
        on slot 1 can never overwrite a conversation's cached prompt (measured: a warm-up on the
        only slot forced the next turn to reprocess 2,510 tokens; on slot 1, 10 tokens)."""
        policy = self.config.policy
        explicit = {"-np", "--parallel", "-kvu", "--kv-unified", "-no-kvu", "--no-kv-unified"}
        if (not policy.residency_guard or (self.model.parallel or policy.parallel) != 1
                or explicit & set([*(self.lane_extra_args or []), *self.model.extra_args])
                or not self.runtime().supports("--kv-unified")):
            return None
        return 1

    def build_command(self) -> list[str]:
        policy = self.config.policy
        runtime = self.runtime()
        warm_slot = self.warm_slot()
        args = [
            runtime.binary,
            "--model",
            str(self.model_path),
            "--alias",
            self.model.name,
            "--device",
            self.device,
            "--gpu-layers",
            str(self.model.gpu_layers if self.model.gpu_layers is not None else policy.gpu_layers),
            "--ctx-size",
            str(self.ctx_size),
            "--parallel",
            str(2 if warm_slot is not None else self.model.parallel or policy.parallel),
            *(["--kv-unified"] if warm_slot is not None else []),
            "--host",
            self.host,
            "--port",
            str(self.port),
            "--flash-attn",
            self.model.flash_attn or policy.flash_attn,
            "--cache-reuse",
            str(self.model.cache_reuse if self.model.cache_reuse is not None else policy.cache_reuse),
            "--reasoning-format",
            "deepseek",
            "--reasoning",
            self.model.reasoning_mode or policy.reasoning_mode,
            "--reasoning-budget",
            str(self.model.reasoning_budget if self.model.reasoning_budget is not None else policy.reasoning_budget),
        ]
        if policy.no_mmproj:
            args.append("--no-mmproj")
        if policy.jinja:
            args.append("--jinja")
        if self.tensor_split:
            args.extend(["--tensor-split", self.tensor_split])
        if self.model.ubatch_size:
            args.extend(["--ubatch-size", str(self.model.ubatch_size)])
        if self.model.threads:
            args.extend(["--threads", str(self.model.threads), "--threads-batch", str(self.model.threads)])
        args.extend(self._draft_args(policy))
        extra = compat_args(runtime, [*(self.lane_extra_args or []), *self.model.extra_args])
        if self.split_placement:
            filtered = []
            extra_iter = iter(extra)
            for argument in extra_iter:
                flag, equals, _ = argument.partition("=")
                if flag in {"--split-mode", "-sm", "--tensor-split", "-ts"}:
                    if not equals:
                        next(extra_iter, None)
                else:
                    filtered.append(argument)
            extra = filtered
            args.extend(["--split-mode", "layer"])
        elif is_qwen4(self.model_path) and "," in self.device and not {"--split-mode", "-sm"} & set(extra):
            args.extend(["--split-mode", "layer"])
        if runtime.supports("--fit") and not {"--fit", "-fit"} & set(extra):
            # Newer builds re-size any setting left unset to fit free memory. This repo sizes
            # context and offload itself (capacity check + placement verification), so keep it off.
            args.extend(["--fit", "off"])
        args.extend(self._host_memory_args(runtime, extra))
        args.extend(extra)
        return args

    def _host_memory_args(self, runtime: RuntimeInfo, extra: list[str]) -> list[str]:
        """Keep host RAM to what llama.cpp needs: no resident copy of the weights, and the
        prompt cache capped (measured: default flags hold ~1x the model in RAM after load and
        grow ~4 GB per 20 distinct prompts; these hold ~0.6 GB flat at the same decode speed).
        Flags a model's extra_args already set win; builds that lack a flag get nothing."""
        policy = self.config.policy
        args: list[str] = []
        ple = qwen4_ple_bytes(self.model_path)
        load_mode = "mmap" if ple else policy.load_mode
        if load_mode != "auto" and not {"--load-mode", "-lm", "--no-mmap", "--mmap"} & set(extra):
            if runtime.supports("--load-mode"):
                args.extend(["--load-mode", load_mode])
            elif load_mode == "none" and runtime.supports("--no-mmap"):
                args.append("--no-mmap")
        if ple and runtime.supports("--lazy-mode") and not {"--lazy-mode", "-lzm"} & set(extra):
            args.extend(["--lazy-mode", "on"])
        if runtime.supports("--cache-ram") and not {"--cache-ram", "-cram"} & set(extra):
            args.extend(["--cache-ram", str(policy.cache_ram_mib)])
        return args

    def _draft_args(self, policy: "PolicyConfig") -> list[str]:
        # Speculative decoding is lossless: the target verifies every proposal. Support
        # both a separate draft GGUF and an embedded head such as Qwen3.8's MTP layer.
        if not self.model.draft_model and not self.model.spec_type:
            return []
        runtime = self.runtime()

        def spelling(modern: str, legacy: str) -> str:
            # Empty flag inventories belong to old/unprobeable runtimes; retain the legacy
            # behavior there. A probed modern runtime gets its canonical spelling.
            return modern if runtime.supports(modern) else legacy

        args: list[str] = []
        spec_type = self.model.spec_type or ("draft-simple" if runtime.supports("--spec-type") else "")
        if spec_type:
            if runtime.flags and not runtime.supports("--spec-type"):
                raise RuntimeError(
                    f"Configured speculative type '{spec_type}' is unsupported by {runtime.binary}."
                )
            args.extend(["--spec-type", spec_type])
        if self.model.draft_model:
            draft_path = resolve_model_path(self.config, replace(self.model, path=self.model.draft_model), draft=True)
            draft_layers = (
                self.model.draft_gpu_layers
                if self.model.draft_gpu_layers is not None else policy.gpu_layers
            )
            args.extend([
                spelling("--spec-draft-model", "--model-draft"), str(draft_path),
                spelling("--spec-draft-ngl", "--gpu-layers-draft"), str(draft_layers),
                spelling("--spec-draft-device", "--device-draft"), self.device,
            ])
        if self.model.draft_max:
            args.extend([spelling("--spec-draft-n-max", "--draft-max"), str(self.model.draft_max)])
        if self.model.draft_min:
            args.extend([spelling("--spec-draft-n-min", "--draft-min"), str(self.model.draft_min)])
        if self.model.draft_p_min > 0:
            args.extend([spelling("--spec-draft-p-min", "--draft-p-min"), str(self.model.draft_p_min)])
        return args

    def start(self) -> None:
        if "," in self.device and self.split_placement is None:
            raise RuntimeError("Multi-GPU startup requires a validated split placement.")
        self.split_canary_result = None
        validate_model_files(self.config, self.model, self.model_path)
        if self.split_placement:
            from dual_gpu_setup.split import split_free_vram

            split_free_vram(self.config, self.split_placement, wait_seconds=20)
        if self.config.policy.kill_busy_ports:
            self.kill_orphan_on_port(self.port)
        elif not _port_is_free(self.port):
            raise RuntimeError(f"Port {self.port} is busy.")

        log_dir = self.run_dir / "server_logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        safe_name = self.model.name.replace(" ", "_").replace("/", "_")
        self.log_path = log_dir / f"{safe_name}.server.log"
        args = self.build_command()
        self.benchmark_settings = _benchmark_settings(args, self.backend, self.model_path)
        self._log_handle = open(self.log_path, "a", encoding="utf-8", errors="replace")
        self._log_handle.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} :: {' '.join(args)} ===\n")
        self._log_handle.write(f"host_os={os_log_line()}\n")
        self._log_handle.flush()
        try:
            self.proc = self._spawn(args)
        except BaseException:
            self._log_handle.close()
            raise
        if LlamaServerProcess.registry is not None:
            try:
                LlamaServerProcess.registry.record(self.proc.pid, self.port, self.model.name)
            except Exception:  # noqa: BLE001 - bookkeeping must not stop a load
                pass

        try:
            self._wait_ready()
            self._verify_placement()
            if self.split_placement:
                reference = Path(self.model.split_canary_reference) if self.model.split_canary_reference else None
                self.split_canary_result = run_split_canary(self.base_url, self.model.name, reference=reference)
                self.split_canary_result["runtime"] = self.runtime().public()
                if not self.split_canary_result["ok"]:
                    raise RuntimeError(f"{self.model.name} failed the split correctness canary "
                                       f"({self.split_canary_result['detail']}).")
        except BaseException:
            self.stop()
            raise

    def _spawn(self, args: list[str]) -> subprocess.Popen:
        return subprocess.Popen(
            args, stdout=self._log_handle, stderr=subprocess.STDOUT,
            env={**backend_env(self.config, self.backend), **(self.extra_env or {})},
            cwd=str(runtime_dir(self.config, self.backend)), **get_host().control.spawn_kwargs(),
        )

    def _wait_ready(self) -> None:
        deadline = time.monotonic() + self.config.project.start_timeout_seconds
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                tail = self._log_tail()
                raise RuntimeError(
                    f"llama-server exited during startup with code {self.proc.returncode}"
                    f"{f' ({tail})' if tail else ''}: {self.log_path}"
                )
            try:
                payload = _get_json(f"{self.base_url}/health", timeout=3)
                if payload.get("status") == "ok":
                    return
            except (urlerror.URLError, TimeoutError, ValueError, OSError):
                pass
            time.sleep(self.config.policy.health_poll_seconds)
        raise RuntimeError(f"llama-server did not become healthy within {self.config.project.start_timeout_seconds}s: {self.log_path}")

    def _log_tail(self, lines: int = 2) -> str:
        """Last lines this launch wrote, e.g. `error: invalid argument: --foo`, for the start error."""
        try:
            text = self.log_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""
        launch = text.rsplit("\n=== ", 1)[-1].splitlines()[1:]  # drop this launch's command header
        output = [line.strip() for line in launch if line.strip() and not line.startswith("host_os=")]
        return " | ".join(output[-lines:])[-400:]

    def _verify_placement(self) -> None:
        """Fail startup unless the expected weights are resident on the target GPUs."""
        if self.split_placement:
            resident = self.resident_by_lane()
            buffers = self._split_buffers()
            for lane, device in zip(self.split_placement.lanes, self.device.split(",")):
                expected = self.split_placement.weights[lane.key]
                # Placement exceptions of up to a whole layer are possible in runtime splits.
                minimum = max(expected * 0.75, expected - 0.75, buffers.get(device, 0.0) - 0.25)
                actual = resident.get(lane.key, 0.0)
                if actual <= 0 or actual < minimum:
                    raise RuntimeError(f"Split placement could not be verified on {lane.key}: "
                                       f"{actual:.2f} GB resident, expected about {expected:.2f} GB.")
            return
        policy_layers = self.model.gpu_layers if self.model.gpu_layers is not None else self.config.policy.gpu_layers
        if policy_layers <= 0:
            return
        try:
            metrics = ({"dedicated_gb": sum(self.resident_by_lane().values())} if self.lane_pci
                       else get_host().gpu.process_metrics([self.proc.pid]).get(self.proc.pid, {}))
        except Exception as exc:  # fail closed: an unverifiable placement is not a ready lane
            raise RuntimeError(f"placement check could not read GPU memory for {self.model.name}: {exc}") from exc
        expected_bytes = self.model_path.stat().st_size
        if is_qwen4(self.model_path):
            expected_bytes = model_bytes(self.config, self.model) - qwen4_ple_bytes(self.model_path)
        expected_bytes = max(0, expected_bytes - int(self.model.offload_gb * 1024**3))  # in system RAM on purpose
        error = placement_error(float(metrics.get("dedicated_gb", 0.0)), expected_bytes, self.device)
        if error:
            raise RuntimeError(f"{self.model.name}: {error}: {self.log_path}")

    def _split_buffers(self) -> dict[str, float]:
        if self.log_path is None:
            return {}
        try:
            lines = self.log_path.read_text(encoding="utf-8", errors="replace").rsplit("\n=== ", 1)[-1].splitlines()
        except OSError:
            return {}
        buffers: dict[str, float] = {}
        for line in lines:
            match = re.search(r"\b((?:ROCm|Vulkan)\d+)\s+(?:model|KV) buffer size\s*=\s*([\d.]+) MiB", line)
            if match:
                device, size = match.groups()
                buffers[device] = buffers.get(device, 0.0) + float(size) / 1024
        return buffers

    def resident_by_lane(self) -> dict[str, float]:
        if not self.lane_pci or self.proc is None or self.proc.poll() is not None:
            return {}
        gpu = get_host().gpu
        usage = gpu.process_adapter_memory([self.pid]).get(self.pid, {})
        adapters = gpu.adapter_memory()
        keys = {adapter.get("pci_bus"): adapter["luid"] for adapter in adapters}
        return {lane: usage[keys.get(bus, bus)] for lane, bus in self.lane_pci.items()
                if keys.get(bus, bus) in usage}

    def actual_ctx(self) -> int:
        try:
            payload = _get_json(f"{self.base_url}/v1/models", timeout=5)
            meta = payload["data"][0].get("meta", {})
            n_ctx = int(meta.get("n_ctx") or 0)
            n_ctx_train = int(meta.get("n_ctx_train") or 0)
            if n_ctx and n_ctx_train:
                return min(n_ctx, n_ctx_train)
            return n_ctx or n_ctx_train or self.ctx_size
        except Exception:  # noqa: BLE001
            return self.ctx_size

    def restart(self) -> None:
        self.stop()
        time.sleep(self.config.policy.settle_seconds_after_restart)
        self.start()

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                get_host().control.terminate_tree(self.proc.pid)
                try:
                    self.proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    pass
        _wait_port_free(self.port, timeout=30)
        if self.proc is not None and LlamaServerProcess.registry is not None:
            try:
                LlamaServerProcess.registry.forget(self.proc.pid)
            except Exception:  # noqa: BLE001
                pass
        if self._log_handle and not self._log_handle.closed:
            self._log_handle.close()
