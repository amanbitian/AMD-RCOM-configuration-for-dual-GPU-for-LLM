"""Other people's coding agents ("harnesses") as the developer in a Studio coding session, on a local model.

Studio starts the harness for one message and stops it again. Between the two:
  * Every model request goes through `Relay`, a private loopback server, so the model, GPU, thinking level and telemetry
    are Studio's, and the harness never needs an account.
  * Every command is put to `Host.allow_command`, so the session's approval setting holds.
  * Every file it writes is backed up and journalled first (`Workspace`), so Undo works.
  * Its settings live in a folder of their own. The person's own settings, sign-ins, plugins and hooks are not read, and
    neither are any that a project brings along: those could run commands without asking.

Qwen Code and OpenCode speak the Agent Client Protocol (JSON-RPC over stdio). Claude Code speaks its own line protocol.
"""
from __future__ import annotations

import json
import os
import queue
import re
import secrets
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

from dual_gpu_setup import coding_context as memory
from dual_gpu_setup.coding_workspace import Workspace, WorkspaceError, kill_tree

STUDIO = "studio"
MIN_WINDOW = 24_576  # their own instructions and tools take 5 to 15 thousand tokens before any work
START_TIMEOUT = 90.0
MAX_REFUSALS = 10  # refused steps after which a harness is left to stop


class HarnessError(Exception):
    """The harness could not be started or stopped working; the message is for the user."""


class Stopped(Exception):
    """The session was cancelled."""


# --------------------------------------------------------------------- which ones there are

def _command(name: str) -> str | None:
    found = shutil.which(name)
    if not found and os.name == "nt" and os.environ.get("APPDATA"):  # npm's folder may be missing from a service's PATH
        path = Path(os.environ["APPDATA"]) / "npm" / f"{name}.cmd"
        found = str(path) if path.is_file() else None
    return found


def _claude() -> str | None:
    """The command line program, or the copy inside the newest VS Code extension."""
    found = _command("claude")
    if found:
        return found
    name = "claude.exe" if os.name == "nt" else "claude"
    copies = (Path.home() / ".vscode" / "extensions").glob(f"anthropic.claude-code-*/resources/native-binary/{name}")

    def version(path: Path) -> tuple[int, ...]:
        match = re.search(r"claude-code-(\d+(?:\.\d+)*)", path.as_posix())
        return tuple(int(n) for n in match[1].split(".")) if match else ()

    newest = max(copies, key=version, default=None)
    return str(newest) if newest else None


_FOUND: dict[str, tuple[str, Callable[[], str | None], str]] = {
    "qwen": ("Qwen Code", lambda: _command("qwen"), "npm install -g @qwen-code/qwen-code"),
    "opencode": ("OpenCode", lambda: _command("opencode"), "npm install -g opencode-ai"),
    "claude": ("Claude Code", _claude, "npm install -g @anthropic-ai/claude-code"),
}
IDS = (STUDIO, *_FOUND)


def name_of(harness: str) -> str:
    return _FOUND[harness][0] if harness in _FOUND else "Studio"


def program(harness: str) -> str | None:
    return _FOUND[harness][1]()


def catalog() -> list[dict]:
    return [{"id": STUDIO, "name": "Studio", "installed": True, "install": ""},
            *({"id": key, "name": name, "installed": bool(find()), "install": install}
              for key, (name, find, install) in _FOUND.items())]


def prefers(model: str) -> str:
    """Qwen Code for Qwen 4 models; Studio's own harness for every other model."""
    return "qwen" if re.search(r"qwen[-_ .]?4(?![\dbB])", model, re.IGNORECASE) else STUDIO


def default_for(model: str) -> str:
    wanted = prefers(model)
    return wanted if wanted == STUDIO or program(wanted) else STUDIO


# --------------------------------------------------------------------- the model, as the harness sees it

class ModelRefused(RuntimeError):
    """The model server refused a request. Passed on as it is: a harness shortens its prompt when it was too long."""

    def __init__(self, status: int, body: str):
        super().__init__(f"Model server returned HTTP {status}: {body[:2000]}")
        self.status, self.body = status, body


def anthropic_chunks() -> Callable[[dict], tuple[dict, bool]]:
    """Reads Anthropic stream events as OpenAI chunks: (chunk, whether the reply is complete)."""
    usage: dict[str, Any] = {}

    def delta(finish: str | None = None, **fields: Any) -> dict:
        return {"choices": [{"delta": fields, "finish_reason": finish}]}

    def read(event: dict) -> tuple[dict, bool]:
        kind = event.get("type")
        if kind == "error":
            return {"error": event.get("error") or "unknown"}, False
        if kind in ("message_start", "message_delta"):
            told = event.get("usage") or (event.get("message") or {}).get("usage") or {}
            usage.update({k: v for k, v in told.items() if isinstance(v, int)})
            cached = usage.get("cache_read_input_tokens", 0)
            chunk = {"usage": {"prompt_tokens": usage.get("input_tokens", 0) + cached
                               + usage.get("cache_creation_input_tokens", 0),
                               "completion_tokens": usage.get("output_tokens", 0),
                               "prompt_tokens_details": {"cached_tokens": cached}}}
            stop = (event.get("delta") or {}).get("stop_reason")
            finish = {"end_turn": "stop", "tool_use": "tool_calls", "max_tokens": "length"}.get(stop, stop)
            return {**(delta(finish) if finish else {}), **chunk}, False
        if kind == "content_block_start" and event["content_block"].get("type") == "tool_use":
            block = event["content_block"]
            return delta(tool_calls=[{"index": event["index"], "id": block["id"],
                                      "function": {"name": block["name"]}}]), False
        if kind == "content_block_delta":
            piece = event["delta"]
            if piece.get("type") == "text_delta":
                return delta(content=piece["text"]), False
            if piece.get("type") == "thinking_delta":
                return delta(reasoning_content=piece["thinking"]), False
            if piece.get("type") == "input_json_delta":
                return delta(tool_calls=[{"index": event["index"],
                                          "function": {"arguments": piece["partial_json"]}}]), False
        return {}, kind == "message_stop"

    return read


_THINKING_KEYS = ("reasoning", "reasoning_effort", "reasoning_budget", "reasoning_budget_tokens",
                  "thinking_budget_tokens", "thinking", "output_config", "context_management", "metadata")


def tidy(api: str, body: dict) -> dict:
    """A harness's request, ready for llama-server. How much the model thinks is the session's setting, not the
    harness's; and chat templates accept system text only at the start."""
    body = {k: v for k, v in body.items() if k not in _THINKING_KEYS}
    body["stream"] = True
    if api == "openai":
        body["stream_options"] = {"include_usage": True}
        return body
    messages: list[dict] = []
    for message in body.get("messages") or []:
        if message.get("role") != "system":
            messages.append(message)
            continue
        content = message.get("content")
        blocks = [{"type": "text", "text": content}] if isinstance(content, str) else list(content or [])
        if messages and messages[-1]["role"] == "user":
            before = messages[-1]["content"]
            before = [{"type": "text", "text": before}] if isinstance(before, str) else list(before)
            messages[-1] = {**messages[-1], "content": before + blocks}
        else:
            messages.append({"role": "user", "content": blocks})
    return {**body, "messages": messages}


def whole(api: str, model: str, reply: dict) -> dict:
    """A streamed reply as one JSON answer, for a request that did not ask for a stream."""
    usage = reply.get("usage") or {}
    read, wrote = usage.get("input_tokens") or 0, usage.get("output_tokens") or 0
    calls = reply["tool_calls"]
    if api == "openai":
        message: dict[str, Any] = {"role": "assistant", "content": reply["content"]}
        if reply["reasoning"]:
            message["reasoning_content"] = reply["reasoning"]
        if calls:
            message["tool_calls"] = [{"id": c["id"], "type": "function",
                                      "function": {"name": c["name"], "arguments": c["arguments"]}} for c in calls]
        return {"id": "chatcmpl-studio", "object": "chat.completion", "created": int(time.time()), "model": model,
                "choices": [{"index": 0, "message": message, "finish_reason": reply["finish_reason"] or "stop"}],
                "usage": {"prompt_tokens": read, "completion_tokens": wrote, "total_tokens": read + wrote}}
    content: list[dict] = [{"type": "text", "text": reply["content"]}] if reply["content"] else []
    for c in calls:
        try:
            arguments = json.loads(c["arguments"] or "{}")
        except json.JSONDecodeError:
            arguments = {}
        content.append({"type": "tool_use", "id": c["id"], "name": c["name"], "input": arguments})
    return {"id": "msg_studio", "type": "message", "role": "assistant", "model": model, "content": content,
            "stop_reason": "tool_use" if calls else "end_turn", "stop_sequence": None,
            "usage": {"input_tokens": read, "output_tokens": wrote}}


class Relay:
    """A model server for one harness, on a random loopback port and behind a random key.

    `answer(api, body, raw)` runs the request and returns the reply; it calls `raw` with every line of the stream."""

    def __init__(self, model: str, answer: Callable[[str, dict, Callable[[bytes], None]], dict]):
        self.key = secrets.token_urlsafe(24)
        relay = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            started = False

            def log_message(self, *_args: Any) -> None:
                pass

            def _allowed(self) -> bool:
                given = self.headers.get("x-api-key") or self.headers.get("Authorization", "").removeprefix("Bearer ")
                if secrets.compare_digest(given.encode(), relay.key.encode()):
                    return True
                self.close_connection = True  # the request body is still unread
                self._json({"error": {"message": "Wrong key.", "type": "authentication_error"}}, 401)
                return False

            def _json(self, value: dict, status: int = 200) -> None:
                data = json.dumps(value).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_HEAD(self) -> None:  # noqa: N802
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_GET(self) -> None:  # noqa: N802
                if self._allowed():
                    self._json({"object": "list", "data": [{"id": model, "object": "model"}]})

            def _raw(self, line: bytes) -> None:
                if not self.started:
                    self.started = True
                    self.close_connection = True
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                self.wfile.write(line)
                self.wfile.flush()

            def _failed(self, exc: Exception) -> None:
                if isinstance(exc, ModelRefused):
                    try:
                        detail = json.loads(exc.body)
                    except ValueError:
                        detail = {"error": {"message": exc.body, "type": "invalid_request_error"}}
                    self._json(detail, exc.status)
                    return
                status = getattr(exc, "status", 500)
                self._json({"error": {"message": str(exc) or type(exc).__name__, "type": "api_error"}},
                           int(status) if isinstance(status, int) else 500)

            def do_POST(self) -> None:  # noqa: N802
                self.started = False
                try:
                    if not self._allowed():
                        return
                    body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                    path = self.path.split("?")[0]
                    if path.endswith("/messages/count_tokens"):
                        self._json({"input_tokens": int(len(json.dumps(body)) / memory.CHARS_PER_TOKEN)})
                        return
                    api = ("openai" if path.endswith("/chat/completions")
                           else "anthropic" if path.endswith("/messages") else "")
                    if not api:
                        self._json({"error": {"message": f"{path} is not available.", "type": "not_found_error"}}, 404)
                        return
                    stream = bool(body.get("stream"))
                    reply = answer(api, body, self._raw if stream else lambda _line: None)
                    if stream:
                        self._raw(b"\n")
                    else:
                        self._json(whole(api, model, reply))
                except Exception as exc:  # noqa: BLE001 - whatever went wrong, the harness must get an answer
                    self.close_connection = True
                    if not self.started:  # a stream that just ends is an error to every client
                        try:
                            self._failed(exc)
                        except OSError:
                            pass  # the harness hung up

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self._server.block_on_close = False
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}"
        threading.Thread(target=self._server.serve_forever, name="coding-harness-relay", daemon=True).start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


# --------------------------------------------------------------------- what a harness may do

@dataclass
class Host:
    """The session a harness works for."""
    workspace: Workspace
    home: Path  # the harness's own settings and history, kept for the session
    model: str
    window: int
    url: str
    key: str
    command_mode: str
    cancel: threading.Event
    halt: threading.Event  # stop this turn, but not the session: it ran out of steps
    allow_command: Callable[[str, str], bool]
    said: Callable[[str, str], None]  # the model's text and thinking, up to a tool call
    used_tool: Callable[[dict], None]
    planned: Callable[[list[dict]], None]
    note: Callable[[str], None]
    waited: Callable[[], float]  # seconds spent waiting for the user so far
    network: dict[str, str] = field(default_factory=dict)  # settings for its internet connections
    started: Callable[[int], None] = lambda pid: None  # gets its process id

    def inside(self, path: Any) -> Path | None:
        try:
            return self.workspace.resolve(path)
        except WorkspaceError:
            return None

    def own(self, path: Any) -> bool:
        try:
            return Path(path).resolve().is_relative_to(self.home.resolve())
        except (OSError, TypeError, ValueError):
            return False

    def may(self, kind: str, paths: list[str], command: str, reason: str) -> bool:
        """The one place that decides. Commands are the user's choice; files are free inside the project folder."""
        if command or kind == "execute":
            return bool(command) and self.allow_command(command, reason)
        if kind in ("edit", "delete", "move"):
            try:
                for path in paths:
                    self.workspace.resolve(path, write=True)
            except WorkspaceError as exc:
                self.note(f"Not allowed: {exc}")
                return False
            return bool(paths)
        if kind in ("read", "search", "think"):
            outside = [path for path in paths if self.inside(path) is None and not self.own(path)]
            if outside:
                self.note(f"Not allowed: {outside[0]} is outside the project folder.")
            return not outside
        return False  # the web, questions, anything new


_ACCOUNTS = ("ANTHROPIC", "CLAUDE", "OPENAI", "QWEN", "OPENCODE", "GEMINI", "GOOGLE_", "DASHSCOPE", "XDG_")


def _environment(settings: dict[str, str]) -> dict[str, str]:
    """This process's environment, without anything that would point a harness at an account or another model."""
    kept = {k: v for k, v in os.environ.items() if not k.upper().startswith(_ACCOUNTS)}
    return {**kept, "PYTHONIOENCODING": "utf-8", "CI": "1", "NO_COLOR": "1",
            "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost", **settings}


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    parts = []
    for item in content or []:
        if isinstance(item, str):
            parts.append(item)
        elif isinstance(item, dict):
            inner = item.get("content")
            parts.append((inner.get("text") if isinstance(inner, dict) else item.get("text")) or "")
    return "\n".join(part for part in parts if part)


_PATH_KEYS = ("file_path", "filePath", "filepath", "absolute_path", "path", "notebook_path", "dir_path")


def _paths(raw: dict, locations: Any = None) -> list[str]:
    found = [item.get("path") for item in locations or [] if isinstance(item, dict)]
    found += [raw.get(key) for key in _PATH_KEYS]
    return list(dict.fromkeys(p for p in found if isinstance(p, str) and p))


class Harness:
    """A running harness. `start`, then one `turn` per request, then `close`."""
    key = ""

    def __init__(self, host: Host, executable: str):
        self.host, self.executable = host, executable
        self.session = ""
        self.used_tools = False
        self.reason = ""  # why the last turn ended early
        self._halted = True  # nothing to interrupt yet
        self._text: list[str] = []
        self._thought: list[str] = []
        self._tools: dict[str, dict] = {}
        self._refused: set[str] = set()
        host.home.mkdir(parents=True, exist_ok=True)
        arguments, environment = self.command()
        options: dict[str, Any] = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW}
                                   if os.name == "nt" else {"start_new_session": True})
        self._errors = tempfile.TemporaryFile()
        try:
            self._process = subprocess.Popen([executable, *arguments], cwd=host.workspace.root,
                                             env=_environment({**host.network, **environment}), stdin=subprocess.PIPE,
                                             stdout=subprocess.PIPE, stderr=self._errors, **options)
        except OSError as exc:
            self._errors.close()
            raise HarnessError(f"{self.name} could not be started: {exc}") from exc
        host.started(self._process.pid)
        self._lines: queue.Queue[dict | None] = queue.Queue()
        threading.Thread(target=self._read, name=f"coding-{self.key}", daemon=True).start()

    @property
    def name(self) -> str:
        return name_of(self.key)

    # what each harness provides
    def command(self) -> tuple[list[str], dict[str, str]]:
        raise NotImplementedError

    def start(self, session: str) -> bool:
        """Begin, carrying on `session` if it still exists. True when it did."""
        raise NotImplementedError

    def turn(self, prompt: str) -> str:
        raise NotImplementedError

    def interrupt(self) -> None:
        raise NotImplementedError

    # the process
    def _read(self) -> None:
        try:
            for line in self._process.stdout:
                try:
                    message = json.loads(line)
                except ValueError:
                    continue  # a stray log line
                if isinstance(message, dict):
                    self._lines.put(message)
        except (OSError, ValueError):
            pass  # closed while reading
        self._lines.put(None)

    def _send(self, message: dict) -> None:
        try:
            self._process.stdin.write((json.dumps(message) + "\n").encode("utf-8"))
            self._process.stdin.flush()
        except (OSError, ValueError) as exc:
            raise HarnessError(self._died()) from exc

    def _died(self) -> str:
        try:
            self._process.wait(2)
            size = self._errors.seek(0, os.SEEK_END)
            self._errors.seek(max(0, size - 1500))
            detail = self._errors.read().decode("utf-8", errors="replace").strip()
        except (OSError, ValueError, subprocess.TimeoutExpired):
            detail = ""
        return f"{self.name} stopped unexpectedly." + (f" {detail}" if detail else "")

    def _next(self, deadline: float | None = None) -> dict:
        while True:
            if self.host.cancel.is_set():
                raise Stopped()
            if deadline and time.monotonic() > deadline:
                raise HarnessError(f"{self.name} did not start within {START_TIMEOUT:.0f} s.")
            if self.host.halt.is_set() and not self._halted:
                self._halted = True
                self.interrupt()
            try:
                message = self._lines.get(timeout=0.1)
            except queue.Empty:
                continue
            if message is None:
                self._lines.put(None)
                raise HarnessError(self._died())
            return message

    def close(self) -> None:
        if self._process.poll() is None:
            kill_tree(self._process)
        try:
            self._process.wait(10)
        except subprocess.TimeoutExpired:
            pass
        for stream in (self._process.stdin, self._process.stdout, self._errors):
            try:
                stream.close()
            except OSError:
                pass

    # the transcript
    def _flush(self) -> str:
        text, thought = "".join(self._text).strip(), "".join(self._thought).strip()
        self._text, self._thought = [], []
        self.host.said(text, thought)
        return text

    def _begin(self, call_id: str, name: str, raw: dict, paths: list[str]) -> dict:
        call = self._tools.setdefault(call_id, {"name": name, "kind": "other", "input": {}, "paths": [],
                                                "started": time.monotonic(), "waited": self.host.waited()})
        if raw:
            call["input"] = raw
        if paths:
            call["paths"] = paths
        return call

    def _finish(self, call_id: str, status: str, output: str, exit_code: int | None = None) -> None:
        call = self._tools.pop(call_id, None)
        if call is None:
            return
        self.used_tools = True
        self._flush()
        raw, detail = call["input"], {}
        for key in ("command", "pattern"):
            if raw.get(key):
                detail[key] = str(raw[key])[:500]
        if call["paths"] and "command" not in detail:
            inside = self.host.inside(call["paths"][0])
            detail["path"] = self.host.workspace.relative(inside) if inside else call["paths"][0]
        spent = time.monotonic() - call["started"] - (self.host.waited() - call["waited"])
        self.host.used_tool({"call_id": call_id, "name": call["name"], "output": output, "exit_code": exit_code,
                             "status": "rejected" if call_id in self._refused else status, "detail": detail,
                             "duration_ms": round(max(0.0, spent) * 1000, 1)})

    def _end_turn(self) -> str:
        for call_id in list(self._tools):
            self._finish(call_id, "failed", "It did not finish.")
        return self._flush()


# --------------------------------------------------------------------- Agent Client Protocol

class AcpHarness(Harness):
    _ids = 0

    def start(self, session: str) -> bool:
        told = self._call("initialize", {
            "protocolVersion": 1, "clientInfo": {"name": "studio", "version": "1"},
            "clientCapabilities": {"fs": {"readTextFile": True, "writeTextFile": True}}}, START_TIMEOUT)
        able = told.get("agentCapabilities") or {}
        where = {"cwd": str(self.host.workspace.root), "mcpServers": []}
        method = ("session/resume" if "resume" in (able.get("sessionCapabilities") or {})
                  else "session/load" if able.get("loadSession") else "")
        if session and method:
            try:
                self._call(method, {"sessionId": session, **where}, START_TIMEOUT)
                self._text, self._thought, self._tools = [], [], {}  # a replay of what the transcript already has
                self.session = session
                return True
            except HarnessError:
                if self._process.poll() is not None:
                    raise
        self.session = self._call("session/new", where, START_TIMEOUT)["sessionId"]
        return False

    def turn(self, prompt: str) -> str:
        self.reason, self._halted = "", False
        for _attempt in range(MAX_REFUSALS):
            refused = len(self._refused)
            reply = self._call("session/prompt", {"sessionId": self.session,
                                                  "prompt": [{"type": "text", "text": prompt}]})
            text = self._end_turn()
            if text or len(self._refused) == refused or self.host.halt.is_set():
                break
            # both of them drop the whole task when one step of it is refused
            prompt = ("That step was not allowed. Do not try it again. Carry on with the rest of the task without it, and "
                      "end with a short summary that says what could not be done.")
        stop = reply.get("stopReason")
        if stop not in ("end_turn", None):
            self.reason = {"max_tokens": "The reply was cut off by the output limit. Send a follow-up to continue.",
                           "cancelled": f"{self.name} stopped before it was finished."}.get(
                               stop, f"{self.name} stopped: {stop}.")
        return text

    def interrupt(self) -> None:
        self._send({"jsonrpc": "2.0", "method": "session/cancel", "params": {"sessionId": self.session}})

    def _call(self, method: str, params: dict, timeout: float | None = None) -> dict:
        self._ids += 1
        wanted = self._ids
        self._send({"jsonrpc": "2.0", "id": wanted, "method": method, "params": params})
        deadline = time.monotonic() + timeout if timeout else None
        while True:
            message = self._next(deadline)
            if "method" in message:
                self._serve(message)
            elif message.get("id") == wanted:
                error = message.get("error")
                if error:
                    detail = error.get("data")
                    detail = (detail.get("details") or detail.get("message")) if isinstance(detail, dict) else detail
                    raise HarnessError(f"{self.name}: {error.get('message', 'error')}" + (f" ({detail})" if detail else ""))
                return message.get("result") or {}

    def _serve(self, message: dict) -> None:
        params, method = message.get("params") or {}, message["method"]
        if method == "session/update":
            self._update(params.get("update") or {})
            return
        if "id" not in message:
            return
        answer = {"session/request_permission": self._permission, "fs/write_text_file": self._write,
                  "fs/read_text_file": self._read_file}.get(method)
        try:
            if answer is None:
                outcome = {"error": {"code": -32601, "message": f"{method} is not supported"}}
            else:
                outcome = {"result": answer(params)}
        except FileNotFoundError as exc:
            outcome = {"error": {"code": -32002, "message": f"Resource not found: {exc}"}}
        except (WorkspaceError, OSError, KeyError, TypeError, ValueError) as exc:
            outcome = {"error": {"code": -32603, "message": str(exc)}}
        self._send({"jsonrpc": "2.0", "id": message["id"], **outcome})

    def _update(self, update: dict) -> None:
        kind = update.get("sessionUpdate")
        if kind == "agent_message_chunk":
            self._text.append(_text_of([update.get("content")]))
        elif kind == "agent_thought_chunk":
            self._thought.append(_text_of([update.get("content")]))
        elif kind == "plan":
            self.host.planned([{"step": str(item.get("content") or ""),
                                "status": "done" if item.get("status") == "completed" else item.get("status")}
                               for item in update.get("entries") or []])
        elif kind in ("tool_call", "tool_call_update") and update.get("toolCallId"):
            self._tool(update)

    def _tool(self, update: dict) -> None:
        call_id, status = update["toolCallId"], update.get("status")
        ended = status in ("completed", "failed")
        if call_id not in self._tools and update["sessionUpdate"] == "tool_call_update" and (ended or not status):
            return  # about a call that has already ended
        raw = update.get("rawInput") if isinstance(update.get("rawInput"), dict) else {}
        name = (update.get("_meta") or {}).get("toolName") or update.get("title") or update.get("kind") or "tool"
        call = self._begin(call_id, str(name), raw, _paths(raw, update.get("locations")))
        call["kind"] = update.get("kind") or call["kind"]
        if status == "in_progress" and not call.get("running"):
            call.update(running=True, started=time.monotonic())  # until now the model was still writing the call
        if not ended:
            return
        result = update.get("rawOutput") if isinstance(update.get("rawOutput"), dict) else {}
        output = (_text_of(update.get("content")) or str(result.get("output") or result.get("error") or "")
                  or str(result.get("fileDiff") or ""))
        if not output and isinstance(update.get("rawOutput"), str):
            output = update["rawOutput"]
        details = result.get("metadata") if isinstance(result.get("metadata"), dict) else {}
        exit_code = details.get("exit")
        if call["kind"] == "execute":
            found = re.search(r"^Exit Code: (-?\d+)$", output, re.MULTILINE)
            exit_code = int(found[1]) if found else exit_code
        exit_code = exit_code if type(exit_code) is int else None
        self._finish(call_id, "failed" if exit_code else status, output, exit_code)

    def _permission(self, params: dict) -> dict:
        wanted = params.get("toolCall") or {}
        call_id = str(wanted.get("toolCallId") or "")
        known = self._tools.get(call_id) or {"kind": "other", "input": {}, "paths": []}
        raw = wanted.get("rawInput") if isinstance(wanted.get("rawInput"), dict) else known["input"]
        kind = wanted.get("kind") or known["kind"]
        command = raw.get("command") if isinstance(raw.get("command"), str) else ""
        if kind == "execute" and not command:
            command = str(wanted.get("title") or "")
        allowed = self.host.may(kind, _paths(raw, wanted.get("locations")) or known["paths"], command,
                                str(raw.get("description") or known["input"].get("description") or ""))
        if not allowed:
            self._refused.add(call_id)
        answer = "allow_once" if allowed else "reject_once"
        choice = next((o["optionId"] for o in params.get("options") or [] if o.get("kind") == answer), None)
        return {"outcome": {"outcome": "selected", "optionId": choice} if choice else {"outcome": "cancelled"}}

    def _write(self, params: dict) -> None:
        self.host.workspace.replace_file(params["path"], params["content"])

    def _read_file(self, params: dict) -> dict:
        target = self.host.inside(params["path"])
        if target is None:
            if not self.host.own(params["path"]):
                raise WorkspaceError(f"{params['path']} is outside the project folder.")
            target = Path(params["path"])
        if not target.is_file():
            raise FileNotFoundError(params["path"])
        text = self.host.workspace.text_of(target)
        line, limit = params.get("line"), params.get("limit")
        if line or limit:
            lines = text.splitlines(keepends=True)[max(0, int(line or 1) - 1):]
            text = "".join(lines[:int(limit)] if limit else lines)
        return {"content": text}


class QwenCode(AcpHarness):
    key = "qwen"

    def command(self) -> tuple[list[str], dict[str, str]]:
        host = self.host
        shell = [] if host.command_mode == "off" else ["run_shell_command"]
        # a project's own Qwen settings could run commands without asking; safe mode leaves them out, and the list of
        # tools and the rule to ask before every command along with them, so it is used only where it is needed
        own_settings = any((host.workspace.root / name).exists() for name in (".qwen", ".mcp.json"))
        (host.home / "settings.json").write_text(json.dumps({
            "privacy": {"usageStatisticsEnabled": False}, "telemetry": {"enabled": False},
            "general": {"enableAutoUpdate": False, "disableAutoUpdate": True},
            # these ask the model more questions behind the scenes, which one local GPU has no time for
            "memory": {"enableManagedAutoMemory": False, "enableManagedAutoDream": False, "enableAutoSkill": False},
            "tools": {"approvalMode": "default", "core": [
                "read_file", "write_file", "edit", "glob", "grep_search", "list_directory", "todo_write", *shell]},
            "permissions": {"ask": ["run_shell_command"], "deny": [
                # not web_fetch: forbidding it forbids commands such as curl too, and it is not in the list above
                "ask_user_question", "enter_plan_mode", "exit_plan_mode", "skill",
                *([] if shell else ["run_shell_command"])]},
            "security": {"auth": {"selectedType": "openai"}},
            "model": {"name": host.model, "generationConfig": {
                "contextWindowSize": host.window, "timeout": 900_000, "maxRetries": 1,
                "samplingParams": {"max_tokens": memory.output_reserve(host.window)}}},
        }), encoding="utf-8")
        return (["--acp", "--approval-mode", "default", "--auth-type", "openai", "--model", host.model,
                 *(["--safe-mode"] if own_settings else []),
                 *([] if shell else ["--exclude-tools", "run_shell_command"])],
                {"QWEN_HOME": str(host.home), "QWEN_RUNTIME_DIR": str(host.home), "OPENAI_API_KEY": host.key,
                 "OPENAI_BASE_URL": f"{host.url}/v1", "OPENAI_MODEL": host.model, "QWEN_CODE_DISABLE_ARTIFACT": "1",
                 "QWEN_CODE_DISABLE_CRON": "1", "QWEN_CODE_DISABLE_WORKFLOWS": "1", "QWEN_CODE_NO_RELAUNCH": "1"})


class OpenCode(AcpHarness):
    key = "opencode"

    def command(self) -> tuple[list[str], dict[str, str]]:
        host = self.host
        config = {
            "autoupdate": False, "share": "disabled", "enabled_providers": ["studio"],
            "model": f"studio/{host.model}", "small_model": f"studio/{host.model}",
            "provider": {"studio": {
                "npm": "@ai-sdk/openai-compatible", "name": "Studio",
                "options": {"baseURL": f"{host.url}/v1", "apiKey": host.key, "timeout": 900_000},
                "models": {host.model: {"name": host.model, "limit": {
                    "context": host.window, "output": memory.output_reserve(host.window)}}}}},
            "permission": {"*": "deny", "read": "allow", "glob": "allow", "grep": "allow", "list": "allow",
                           "todowrite": "allow", "todoread": "allow", "edit": "ask", "external_directory": "ask",
                           "bash": "deny" if host.command_mode == "off" else "ask"},
        }
        shared = host.home.parent.parent / "shared" / self.key  # what it downloads, so that it does so only once
        folders = {f"XDG_{name}_HOME": str(home / name.lower()) for name, home in (
            ("DATA", host.home), ("STATE", host.home), ("CONFIG", shared), ("CACHE", shared))}
        off = {f"OPENCODE_DISABLE_{name}": "1" for name in (
            "AUTOUPDATE", "MODELS_FETCH", "CLAUDE_CODE", "EXTERNAL_SKILLS", "PROJECT_CONFIG", "LSP_DOWNLOAD", "SHARE",
            "DEFAULT_PLUGINS")}
        return ["acp", "--pure"], {**folders, **off, "OPENCODE_CONFIG_CONTENT": json.dumps(config)}


# --------------------------------------------------------------------- Claude Code

class ClaudeCode(Harness):
    key = "claude"
    KINDS = {"Read": "read", "Glob": "search", "Grep": "search", "Edit": "edit", "Write": "edit", "Bash": "execute"}

    def __init__(self, host: Host, executable: str, session: str = ""):
        self._resume = session
        self._changing: dict[str, Callable[[], None]] = {}
        super().__init__(host, executable)

    def command(self) -> tuple[list[str], dict[str, str]]:
        host = self.host
        tools = [name for name in self.KINDS if name != "Bash" or host.command_mode != "off"]
        arguments = ["-p", "--safe-mode", "--model", host.model, "--input-format", "stream-json",
                     "--output-format", "stream-json", "--verbose", "--permission-mode", "default",
                     "--permission-prompt-tool", "stdio", "--setting-sources", "", "--strict-mcp-config",
                     "--tools", ",".join(tools), "--settings",
                     json.dumps({"permissions": {"ask": ["Bash"], "deny": ["WebFetch", "WebSearch"]}})]
        if self._resume:
            arguments += ["--resume", self._resume]
        window = str(host.window)
        return arguments, {
            "ANTHROPIC_BASE_URL": host.url, "ANTHROPIC_AUTH_TOKEN": host.key, "CLAUDE_CONFIG_DIR": str(host.home),
            **{f"ANTHROPIC_DEFAULT_{name}_MODEL": host.model for name in ("HAIKU", "SONNET", "OPUS")},
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1", "DISABLE_AUTOUPDATER": "1", "DISABLE_TELEMETRY": "1",
            "CLAUDE_CODE_ATTRIBUTION_HEADER": "0",  # changes with every request, so nothing after it could be cached
            "CLAUDE_CODE_MAX_CONTEXT_TOKENS": window, "CLAUDE_CODE_AUTO_COMPACT_WINDOW": window,
            "CLAUDE_CODE_MAX_OUTPUT_TOKENS": str(memory.output_reserve(host.window)),
            "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1", "CLAUDE_CODE_DISABLE_BACKGROUND_TASKS": "1",
            "API_TIMEOUT_MS": "900000"}

    def start(self, session: str) -> bool:
        self._send({"type": "control_request", "request_id": "start", "request": {"subtype": "initialize"}})
        deadline = time.monotonic() + START_TIMEOUT
        while self._next(deadline).get("type") != "control_response":
            pass
        self.session = session
        return bool(session)

    def turn(self, prompt: str) -> str:
        self.reason, self._halted = "", False
        self._send({"type": "user", "message": {"role": "user", "content": [{"type": "text", "text": prompt}]}})
        try:
            while True:
                message = self._next()
                kind = message.get("type")
                self.session = message.get("session_id") or self.session
                if kind == "assistant":
                    self._assistant(message["message"].get("content") or [])
                elif kind == "user":
                    self._results(message["message"].get("content"))
                elif kind == "control_request":
                    self._decide(message)
                elif kind == "system" and message.get("subtype") == "compact_boundary":
                    self.host.note("Claude Code summarised the conversation to free up context.")
                elif kind == "result":
                    break
        finally:
            for written in self._changing.values():  # also after Stop: what it wrote must be possible to undo
                written()
            self._changing.clear()
        text = self._end_turn()
        if message.get("is_error") or message.get("subtype") not in ("success", None):
            self.reason = str(message.get("result") or message.get("subtype") or "Claude Code reported an error.")[:1000]
        return text

    def interrupt(self) -> None:
        self._send({"type": "control_request", "request_id": "halt", "request": {"subtype": "interrupt"}})

    def _assistant(self, blocks: list) -> None:
        for block in blocks:
            if block.get("type") == "text":
                self._text.append(block["text"])
            elif block.get("type") == "thinking":
                self._thought.append(block["thinking"])
            elif block.get("type") == "tool_use":
                raw = block.get("input") or {}
                self._begin(block["id"], block["name"], raw, _paths(raw))

    def _results(self, blocks: Any) -> None:
        for block in blocks if isinstance(blocks, list) else []:
            if block.get("type") != "tool_result":
                continue
            call_id, wrong = block["tool_use_id"], bool(block.get("is_error"))
            written = self._changing.pop(call_id, None)
            if written:
                written()
            output, code = _text_of(block.get("content")), None
            if (self._tools.get(call_id) or {}).get("name") == "Bash" and call_id not in self._refused:
                found = re.match(r"Exit code (\d+)", output)
                code = int(found[1]) if found else None if wrong else 0
            self._finish(call_id, "failed" if wrong else "completed", output, code)

    def _decide(self, message: dict) -> None:
        request, answer_to = message["request"], message["request_id"]
        if request.get("subtype") != "can_use_tool":
            self._send({"type": "control_response", "response": {
                "subtype": "error", "request_id": answer_to, "error": "not supported"}})
            return
        raw, name, call_id = request.get("input") or {}, request.get("tool_name"), request.get("tool_use_id") or ""
        kind, paths = self.KINDS.get(name, "other"), _paths(raw)
        allowed = self.host.may(kind, paths, str(raw.get("command") or "") if name == "Bash" else "",
                                str(raw.get("description") or ""))
        if allowed and kind == "edit":  # it writes the file itself, so the backup is taken now
            try:
                self._changing[call_id] = self.host.workspace.watch(paths[0])
            except (WorkspaceError, OSError) as exc:
                self.host.note(f"Not allowed: {exc}")
                allowed = False
        if not allowed:
            self._refused.add(call_id)
        self._send({"type": "control_response", "response": {
            "subtype": "success", "request_id": answer_to, "response":
            {"behavior": "allow", "updatedInput": raw} if allowed else
            {"behavior": "deny", "message": "Not allowed here. Do not retry it; continue without it."}}})


def launch(harness: str, host: Host, session: str) -> tuple[Harness, bool]:
    """Start a harness. Returns it, and whether it carried on the earlier `session`."""
    executable = program(harness)
    if not executable:
        raise HarnessError(f"{name_of(harness)} is not installed.")
    if harness == "claude":
        if session and not any(host.home.glob(f"projects/*/{session}.jsonl")):
            session = ""
        running: Harness = ClaudeCode(host, executable, session)
    else:
        running = {"qwen": QwenCode, "opencode": OpenCode}[harness](host, executable)
    try:
        return running, running.start(session)
    except BaseException:
        running.close()
        raise
