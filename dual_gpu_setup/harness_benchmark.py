"""Run one versioned evaluation case on a loaded local model."""
from __future__ import annotations

import functools
import json
import logging
import os
import runpy
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from dual_gpu_setup import threejs_asset
from dual_gpu_setup.agent_jobs import AgentJobs, JobError, required_text, target_config

EVAL_DIR = Path(__file__).resolve().parent.parent / "evaluations" / "harness-v1"
IMAGE = "python:3.12-slim"
SYSTEM = "Complete the supplied evaluation case. Use the provided workspace and deliver the requested files."
OPTIONS = {"temperature": 0, "top_k": 1, "seed": 7, "reasoning_effort": "none",
           "chat_template_kwargs": {"enable_thinking": False}}
OUTPUT_TOKENS = 2048
HARNESS_NAMES = {"direct-api-baseline": "Direct API baseline", "opencode": "OpenCode", "studio": "Studio"}
LOGGER = logging.getLogger(__name__)


def local_model_request(base_url: str, body: dict, timeout: float):
    body = {**body, **OPTIONS}
    limit = body.pop("max_completion_tokens", None) or body.get("max_tokens") or OUTPUT_TOKENS
    body["max_tokens"] = min(limit, OUTPUT_TOKENS)
    request = urllib.request.Request(base_url + "/v1/chat/completions", data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json", "Authorization": "Bearer local"})
    return urllib.request.urlopen(request, timeout=timeout)


def opencode_executable() -> str | None:
    candidate = shutil.which("opencode.exe" if os.name == "nt" else "opencode")
    if candidate:
        return candidate
    shim = shutil.which("opencode.cmd") if os.name == "nt" else None
    if shim:
        native = Path(shim).parent / "node_modules/opencode-ai/bin/opencode.exe"
        if native.is_file():
            return str(native)
    return None


@functools.lru_cache(maxsize=16)
def docker_ready(exe: str | None, interval: int) -> bool:
    if not exe:
        return False
    try:
        result = subprocess.run([exe, "image", "inspect", IMAGE], stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL, timeout=3, check=False)
        return result.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def run_in_container(exe: str, argv: list[str], *, cwd: Path, **kwargs):
    root = cwd.resolve()
    args = []
    for arg in argv[1:]:
        mapped = Path(arg) if "\n" not in arg and len(arg) < 300 else None
        if mapped is not None and mapped.is_absolute() and mapped.is_relative_to(root):
            arg = "/case/" + mapped.relative_to(root).as_posix()
        args.append(arg)
    name = f"dgpu-eval-{uuid.uuid4().hex}"
    command = [exe, "run", "--rm", "--pull", "never", "--name", name, "-i", "--network", "none",
               "--read-only", "--tmpfs", "/tmp:rw,noexec,nosuid,size=32m", "--pids-limit", "64",
               "--memory", "256m", "--cpus", "1.0", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
               "--user", "65534:65534", "--mount", f"type=bind,source={root},target=/case,readonly",
               "--workdir", "/case", "--entrypoint", "python", IMAGE, *args]
    try:
        return subprocess.run(command, cwd=root, **kwargs)
    except subprocess.TimeoutExpired:
        try:
            subprocess.run([exe, "rm", "-f", name], timeout=10, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, check=False)
        except (OSError, subprocess.TimeoutExpired):
            pass
        raise


class _LocalModelProxy(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        pass

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self.send_error(404, "Unsupported endpoint")
            return
        with self.server.budget_lock:
            admitted = self.server.requests < 24
            if admitted:
                self.server.requests += 1
        if not admitted:
            self.send_error(429, "Unsupported endpoint or benchmark request limit reached")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length < 2_000_000:
                self.send_error(400, "Invalid request length")
                return
            body = json.loads(self.rfile.read(length))
            body["model"] = self.server.model
            if self.server.slot is not None:
                body["id_slot"] = self.server.slot
            if body.get("stream"):
                body["stream_options"] = {"include_usage": True}
            upstream = local_model_request(self.server.endpoint, body, self.server.timeout_seconds)
        except urllib.error.HTTPError as exc:
            self.send_response(exc.code)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(exc.read())
            return
        except (OSError, TypeError, ValueError):
            self.send_error(502, "The local model could not read the benchmark request")
            return
        with upstream:
            self.send_response(200)
            self.send_header("Content-Type", upstream.headers.get("Content-Type", "application/json"))
            self.end_headers()
            try:
                for line in upstream:
                    self.wfile.write(line)
                    self.wfile.flush()
            except OSError:
                pass


def run_opencode(exe: str, workspace: Path, task: dict, target: dict, timeout: float) -> dict:
    proxy = ThreadingHTTPServer(("127.0.0.1", 0), _LocalModelProxy)
    proxy.endpoint, proxy.model = target["endpoint"], target["model"]
    proxy.timeout_seconds, proxy.requests = timeout, 0
    proxy.slot = target.get("slot")
    proxy.budget_lock = threading.Lock()
    threading.Thread(target=proxy.serve_forever, daemon=True).start()
    try:
        config_dir = workspace.parent / "opencode"
        config_dir.mkdir()
        config_file = config_dir / "opencode.json"
        name = target["model"]
        config_file.write_text(json.dumps({
            "model": f"dgpu/{name}", "small_model": f"dgpu/{name}", "enabled_providers": ["dgpu"],
            "share": "disabled", "autoupdate": False, "lsp": False, "formatter": False,
            "provider": {"dgpu": {"npm": "@ai-sdk/openai-compatible", "name": "Dual GPU Studio",
                                  "options": {"baseURL": f"http://127.0.0.1:{proxy.server_address[1]}/v1",
                                              "apiKey": "local"},
                                  "models": {name: {"name": name, "tool_call": True,
                                                     "limit": {"context": target["context_window"],
                                                               "output": OUTPUT_TOKENS}}}}},
            "permission": {"*": "deny", "external_directory": "deny", "read": "allow", "glob": "allow",
                           "grep": "allow", "list": "allow", "edit": "allow", "write": "allow", "todowrite": "allow"},
        }), encoding="utf-8")
        env = {key: value for key, value in os.environ.items()
               if not key.startswith(("OPENCODE_", "OPENAI_", "ANTHROPIC_"))}
        env.update({"OPENCODE_CONFIG": str(config_file), "OPENCODE_DISABLE_PROJECT_CONFIG": "1",
                    "OPENCODE_DISABLE_CLAUDE_CODE": "1", "OPENCODE_DISABLE_MODELS_FETCH": "1",
                    "OPENCODE_DISABLE_AUTOUPDATE": "1", "OPENCODE_DISABLE_LSP_DOWNLOAD": "1",
                    **{f"XDG_{part.upper()}_HOME": str(config_dir / part) for part in ("config", "cache", "state", "data")}})
        with (config_dir / "events.jsonl").open("wb") as stdout, (config_dir / "stderr.log").open("wb") as stderr:
            result = subprocess.run([exe, "run", "--pure", "--format", "json", "--dir", str(workspace),
                                     "-m", f"dgpu/{name}", SYSTEM + "\n\n" + task["prompt"]],
                                    cwd=workspace, env=env, timeout=timeout, stdout=stdout, stderr=stderr,
                                    stdin=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if proxy.requests == 0:
            raise JobError("OpenCode could not complete a request to the local model.")
        return {"model_requests": proxy.requests, "harness_exit_code": result.returncode}
    finally:
        proxy.shutdown()
        proxy.server_close()


class HarnessBenchmarks(AgentJobs):
    def __init__(self, path: Path, preflight, reserve_model):
        self.grader = runpy.run_path(str(EVAL_DIR / "grade.py"))
        self.manifest, self.cases, self.key = self.grader["load_dataset"]()
        self.reserve_model = reserve_model
        super().__init__(path, preflight, None)

    def catalog(self) -> dict:
        docker = shutil.which("docker")
        harnesses = [{"id": ident, "name": label, "available": ident != "opencode" or bool(opencode_executable())}
                     for ident, label in HARNESS_NAMES.items()]
        harnesses.append({"id": "cline", "name": "Cline (manual connection)", "available": False})
        return {"suite": self.manifest["id"], "categories": self.manifest["categories"],
                "cases": [{key: task[key] for key in ("id", "name", "category")} for task in self.cases.values()],
                "harnesses": harnesses,
                "code_grader_ready": docker_ready(docker, int(time.monotonic() // 10)), "code_grader_image": IMAGE,
                "runs": self.recent()}

    def normalize_request(self, payload: dict) -> dict:
        allowed = {"case", "harness", "lane", "model", "context_window", "max_runtime_minutes", "idempotency_key"}
        if set(payload) - allowed:
            raise JobError("The benchmark request contains unsupported fields.")
        case_id = required_text(payload, "case", 40)
        harness = required_text(payload, "harness", 40)
        task = self.cases.get(case_id)
        if task is None or harness not in HARNESS_NAMES:
            raise JobError("Select an available benchmark case and harness.")
        category = task["category"]
        if harness == "studio" and category != "threejs" or harness == "direct-api-baseline" and category == "repo":
            raise JobError("This harness does not support the selected category.")
        if harness == "opencode" and not opencode_executable():
            raise JobError("An OpenCode executable was not found.", 503)
        if category in {"coding", "repo"} and not docker_ready(shutil.which("docker"), int(time.monotonic() // 10)):
            raise JobError(f"Start Docker with the local {IMAGE} image to grade Python submissions.", 503)
        runtime = payload.get("max_runtime_minutes", 5)
        if type(runtime) is not int or not 1 <= runtime <= 15:
            raise JobError("Benchmark runtime must be an integer from 1 to 15 minutes.")
        request = {"case": case_id, "harness": harness, **target_config(payload), "max_runtime_minutes": runtime,
                   "skill_version": str(self.manifest["version"])}
        if "idempotency_key" in payload:
            request["idempotency_key"] = required_text(payload, "idempotency_key", 200)
        return request

    def _run(self, job_id: str, request: dict) -> None:
        started = time.monotonic()
        timeout = request["max_runtime_minutes"] * 60
        result: dict = {}
        try:
            task = self.cases[request["case"]]
            with tempfile.TemporaryDirectory(prefix="dgpu-benchmark-") as scratch:
                workspace = Path(scratch) / "case"
                self.grader["prepare"](task, workspace)
                if self._get(job_id)["status"] != "running":
                    raise JobError("Benchmark cancelled.")
                with self.reserve_model(request) as target:
                    self._submit_case(task, request["harness"], target, workspace, timeout, result)
                self._save(job_id, result)
                if self._get(job_id)["status"] != "running":
                    raise JobError("Benchmark cancelled.")
                executable = shutil.which("docker")
                uses_code = task["category"] in {"coding", "repo"}
                runner = functools.partial(run_in_container, executable) if uses_code else subprocess.run
                result["grade"] = self.grader["grade"](task, self.key[task["id"]], workspace,
                                                       run_code=uses_code, timeout=12, test_timeout=45, runner=runner)
                self._finish_after_save(job_id, result, started, "completed")
        except (JobError, OSError, ValueError, TypeError, KeyError, subprocess.TimeoutExpired) as exc:
            self._finish_after_save(job_id, result, started, "failed", str(exc))
        except Exception:
            LOGGER.exception("Harness benchmark %s failed", job_id)
            self._finish_after_save(job_id, result, started, "failed", "Benchmark execution failed. See the service log.")
        finally:
            with self._lock:
                self._active.pop(job_id, None)

    def _submit_case(self, task, harness, target, workspace, timeout, result):
        if harness == "opencode":
            executable = opencode_executable()
            if not executable:
                raise JobError("An OpenCode executable was not found.", 503)
            result.update(run_opencode(executable, workspace, task, target, timeout))
            return

        def complete(messages):
            payload = {"model": target["model"], "messages": messages, "response_format": {"type": "json_object"}}
            if target.get("slot") is not None:
                payload["id_slot"] = target["slot"]
            with local_model_request(target["endpoint"], payload, timeout) as resp:
                reply = json.load(resp)
            result["usage"] = reply.get("usage", {})
            return reply["choices"][0]["message"]["content"]

        if harness == "studio":
            brief = json.dumps({"task": task["prompt"], "max_dimensions": task["max_dimensions"]})
            text = complete([{"role": "system", "content": threejs_asset.instructions()},
                             {"role": "user", "content": brief}])
            (workspace / "scene.json").write_text(text, encoding="utf-8")
            return
        brief = task["prompt"] + "\n\nSupplied files:\n" + json.dumps(task.get("files", {}), ensure_ascii=False)
        brief += "\n\nReturn a JSON object with a files object mapping each requested path to its full UTF-8 text."
        text = complete([{"role": "system", "content": SYSTEM}, {"role": "user", "content": brief}])
        submitted = json.loads(text)["files"]
        if not isinstance(submitted, dict) or not set(submitted) <= set(task["deliverables"]):
            raise JobError("The model returned missing or unexpected file paths.")
        for name, content in submitted.items():
            path = self.grader["child"](workspace, name)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content.encode("utf-8"))
