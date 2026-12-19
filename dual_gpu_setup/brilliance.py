"""Managed single-card Qwen4 deployments using the packaged Windows Brilliance runtime."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import time
from urllib import error as urlerror

from dual_gpu_setup.config import AppConfig, LaneConfig, ModelConfig
from dual_gpu_setup.lmstudio import RuntimeInfo
from dual_gpu_setup.server import LlamaServerProcess, _get_json


class BrillianceProcess(LlamaServerProcess):
    @property
    def package(self) -> Path:
        return Path(self.model.brilliance_root)

    def runtime(self) -> RuntimeInfo:
        if self._runtime is None:
            manifest = json.loads((self.package / "MANIFEST.json").read_text(encoding="utf-8-sig"))
            self._runtime = RuntimeInfo(str(self.package / "bin" / "radiance.exe"), "brilliance",
                                        str(manifest["brilliance"]), commit=str(manifest["source_commit"]))
        return self._runtime

    @classmethod
    def for_single_lane(cls, config: AppConfig, lane: LaneConfig, model: ModelConfig, model_path: Path,
                        ctx_size: int, run_dir: Path) -> BrillianceProcess:
        if os.name != "nt" or not lane.pci_bus or lane.key != model.pin_lane or ctx_size > model.ctx_size:
            raise ValueError("Brilliance requires Windows, its configured PCI-pinned lane, and context within its configured budget.")
        if not re.fullmatch(r"[a-zA-Z0-9_.-]+", model.name):
            raise ValueError("A managed Brilliance model name may contain letters, numbers, periods, underscores and hyphens.")
        process = cls(config=config, backend="brilliance", device=f"ROCm@{lane.pci_bus}", port=lane.port,
                      model=model, model_path=model_path, ctx_size=ctx_size, run_dir=run_dir,
                      host="127.0.0.1", lane_pci={lane.key: lane.pci_bus}, physical_device=lane.pci_bus)
        binary = process.runtime().binary
        if not Path(binary).is_file() or not (process.package / "share" / "radiance-qwen4").is_dir():
            raise ValueError(f"Brilliance package or Qwen4 plugins missing under {process.package}.")
        probe = subprocess.run([binary, "--list-cards"], cwd=process.package, env=process._environment(),
                               creationflags=subprocess.CREATE_NO_WINDOW, capture_output=True, text=True,
                               errors="replace", timeout=20, check=True)
        matches = [index for index, bus in re.findall(r"(?m)^device (\d+) ([\da-fA-F:.]+) 0\s*$", probe.stdout)
                   if bus.lower() == lane.pci_bus.lower()]
        if len(matches) != 1:
            raise ValueError(f"Brilliance did not resolve PCI {lane.pci_bus} to exactly one discrete GPU.")
        process.extra_env = {"HIP_VISIBLE_DEVICES": matches[0]}
        return process

    def _environment(self) -> dict[str, str]:
        controlled = {"HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL", "RADIANCE_HOME"}
        env = {key: value for key, value in os.environ.items()
               if key.upper() not in controlled and not key.upper().startswith("BRILLIANCE_")}
        env["RADIANCE_HOME"] = os.pathsep.join(str(self.package / "share" / root) for root in ("radiance-qwen4", "radiance"))
        env["BRILLIANCE_SERVER_KERNELS"] = "libr4d_qwen4,libr4d,libavx,libgeneric,libref,spechub"
        env["BRILLIANCE_NO_UPDATE_CHECK"] = "1"
        return {**env, **(self.extra_env or {})}

    @property
    def settings_path(self) -> Path:
        return self.run_dir / "server_logs" / f"{self.model.name}.brilliance.yaml"

    def _settings(self) -> str:
        drafts = self.model.spec_type == "draft-dflash"
        return (
            f"server:\n  host: 127.0.0.1\n  port: {self.port}\n"
            "memory:\n  gpu-headroom-mib: 768\nscheduler:\n  load-timeout: 600s\nmodels:\n"
            f"  {self.model.name}:\n    model: {json.dumps(self.model_path.as_posix(), ensure_ascii=False)}\n"
            "    tp: 1\n    max-num-seqs: 1\n"
            f"    max-model-len: {self.ctx_size}\n    kv-cache-dtype: i8\n"
            "    prefix-cache-mib: 2048\n    checkpoint-slots: 32\n"
            f"    num-speculative-tokens: {'auto' if drafts else '0'}\n"
            f"    draft-window: {'adaptive' if drafts else 'fixed'}\n"
            f"    draft-hybrid: {'on' if drafts else 'off'}\n"
            f"    checkpoint-draft-window: {'true' if drafts else 'false'}\n"
            "    ngram-placement: ram\n"
        )

    def warm_slot(self) -> None:
        return None

    def build_command(self) -> list[str]:
        return [self.runtime().binary, "--config", str(self.settings_path)]

    def _spawn(self, args: list[str]) -> subprocess.Popen:
        self.settings_path.write_text(self._settings(), encoding="utf-8")
        startup = subprocess.STARTUPINFO(dwFlags=subprocess.STARTF_USESHOWWINDOW, wShowWindow=0)
        return subprocess.Popen(args, cwd=self.package, env=self._environment(), stdout=self._log_handle,
                                stderr=subprocess.STDOUT, startupinfo=startup,
                                creationflags=subprocess.CREATE_NEW_CONSOLE)

    def _wait_ready(self) -> None:
        deadline = time.monotonic() + max(600, self.config.project.start_timeout_seconds)
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"Brilliance exited ({self.proc.returncode}): {self._log_tail()}")
            try:
                data = _get_json(f"{self.base_url}/v1/models", timeout=3)["data"]
                if any(item.get("id") == self.model.name for item in data):
                    return
            except (urlerror.URLError, TimeoutError, ValueError, OSError, KeyError):
                pass
            time.sleep(self.config.policy.health_poll_seconds)
        raise RuntimeError(f"Brilliance did not start: {self.log_path}")

    def _verify_placement(self) -> None:
        lane = self.model.pin_lane
        logs = self.log_path.read_text(encoding="utf-8", errors="replace").rsplit("\n=== ", 1)[-1]
        expected_options = {"max-model-len": str(self.ctx_size), "kv-cache-dtype": "i8", "ngram-placement": "ram",
                            "num-speculative-tokens": "7" if self.model.spec_type else "0",
                            "draft-hybrid": "on" if self.model.spec_type else "off"}
        for flag, value in expected_options.items():
            if not re.search(rf"(?m)^I\s+--{flag}\s+{re.escape(value)}\s", logs):
                raise RuntimeError(f"Brilliance did not report the configured --{flag}={value}: {self.log_path}")
        if not re.search(rf"(?m)^I\s+card {re.escape(self.lane_pci[lane])}\s+rank 0\s", logs):
            raise RuntimeError(f"Brilliance did not report the expected PCI GPU for {lane}: {self.log_path}")
        resident = 0.0
        for _ in range(5):
            resident = self.resident_by_lane().get(lane, 0.0)
            if resident >= self.model.size_gb * 0.75:
                return
            time.sleep(1)
        raise RuntimeError(f"Brilliance placement could not be verified on {lane}: {resident:.2f} GiB resident.")

    def start(self) -> None:
        super().start()
        self.benchmark_settings = {**(self.benchmark_settings or {}), "engine": "brilliance", "kv_cache": "i8",
                                   "ngram_placement": "ram", "spec_type": self.model.spec_type or "plain",
                                   "draft_hybrid": self.model.spec_type == "draft-dflash"}

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            subprocess.run([self.runtime().binary, "--send-ctrl-break", str(self.pid)], cwd=self.package,
                           creationflags=subprocess.CREATE_NO_WINDOW, timeout=10, check=True)
            self.proc.wait(timeout=90)
        super().stop()
