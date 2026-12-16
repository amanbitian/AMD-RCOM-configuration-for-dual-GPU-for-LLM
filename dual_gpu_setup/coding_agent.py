"""The Studio coding agent: a tool-calling loop on a local model that builds a code base in one folder.

The service supplies three callables, so this module knows nothing about lanes or telemetry:
  prepare(root, request) -> {"project_id", "agent_session_id"}
  complete(target, build_prompt, tools, on_delta, cancel, meta) -> reply (see `stream_chat`) plus run details;
      build_prompt(context_window) returns (messages, max_tokens) that fit the model that was resolved
  record_tool(meta, event)

A task runs in a loop. The developer model works until it says it is done; an independent reviewer (read-only, in a
fresh conversation, usually another model) checks the result; its findings go back to the developer until it passes.
Only a pass completes the session. `coding_context` decides what the models are shown.
The developer is this loop, or another coding agent that Studio runs (`coding_harness`); the reviewer is always this one.
Every message, tool result and file change is written to `coding_agent.sqlite3` as it happens.
"""
from __future__ import annotations

import http.client
import json
import logging
import os
import platform
import re
import socket
import sqlite3
import threading
import time
import uuid
from contextlib import closing, contextmanager, nullcontext
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

from dual_gpu_setup import coding_context as memory
from dual_gpu_setup import coding_harness as harnesses
from dual_gpu_setup.coding_workspace import (
    Workspace, WorkspaceError, open_project_folder, run_command, syntax_check,
)

LOGGER = logging.getLogger(__name__)
SOURCE = "coding_agent"
COMMAND_MODES = ("ask", "auto", "off")
ACTIVE = ("running", "waiting_approval", "cancel_requested")
MAX_ACTIVE = 2
DEFAULT_STEPS = 150  # a safety net: `memory.Progress` is what stops a model that is going in circles
MAX_STEPS = 400
REVIEW_STEPS = 40
DEFAULT_ROUNDS = 3  # review -> fix -> review ...
MAX_ROUNDS = 6
MAX_NUDGES = 3
MAX_LOOPS = 3  # replies in a row that got stuck: repeating themselves, or thinking up to the output limit
REVIEW_REPLY_TOKENS = 8192  # a reviewer needs no more; unbounded, small models deliberate for minutes
REPETITION = "repetition"  # finish_reason of a reply that was stopped because it repeated itself
MAX_IDLE_COMPACTIONS = 5
MAX_STAGES = 12
NEARLY_FULL = 0.9  # of the context window: the point at which the user is warned


class AgentError(Exception):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


class Cancelled(Exception):
    pass


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


# --------------------------------------------------------------------- model transport

def stream_chat(base_url: str, payload: dict, on_delta: Callable[[str, str], bool | None], cancel: threading.Event,
                timeout: float = 900, *, anthropic: bool = False, raw: Callable[[bytes], None] | None = None) -> dict:
    """One streamed chat completion from a local llama-server. `cancel` closes the connection, which stops the model.
    So does `on_delta` returning True: the model is repeating itself, and what it wrote so far is returned.
    `anthropic`: the request is in Anthropic's format. `raw` is given every line of the stream as it arrives.

    Returns content, reasoning, tool_calls [{id, name, arguments}], finish_reason, backend (usage/timings) and the
    first-token timings the dashboard records."""
    url = urlparse(base_url)
    connection = http.client.HTTPConnection(url.hostname, url.port, timeout=timeout)
    finished = threading.Event()
    started = time.monotonic()
    content: list[str] = []
    reasoning: list[str] = []
    calls: dict[int, dict] = {}
    backend: dict[str, Any] = {}
    marks: dict[str, float] = {}
    translate = harnesses.anthropic_chunks() if anthropic else None
    try:
        connection.connect()
        sock = connection.sock  # http.client drops its reference once the response takes over

        def abort() -> None:
            while not finished.is_set():
                if cancel.wait(0.1):
                    if not finished.is_set():
                        try:
                            sock.shutdown(socket.SHUT_RDWR)  # enough to wake a blocked read on Linux
                            if os.name == "nt":
                                socket.close(sock.detach())  # Windows needs the handle closed
                        except (OSError, ValueError):
                            pass
                    return

        threading.Thread(target=abort, name="coding-agent-abort", daemon=True).start()
        connection.request("POST", url.path.rstrip("/") + ("/v1/messages" if anthropic else "/v1/chat/completions"),
                           body=json.dumps(payload).encode("utf-8"),
                           headers={"Content-Type": "application/json", "Authorization": "Bearer local"})
        response = connection.getresponse()
        if response.status >= 400:
            raise harnesses.ModelRefused(response.status, response.read().decode("utf-8", errors="replace"))
        complete = False
        while not complete:
            if cancel.is_set():
                raise Cancelled()
            line = response.readline()
            if not line:
                break
            if raw:
                raw(line)
            text = line.decode("utf-8", errors="replace").strip()
            if not text.startswith("data:"):
                continue
            data = text[5:].strip()
            if data == "[DONE]":
                complete = True
                continue
            try:
                chunk = json.loads(data)
            except json.JSONDecodeError:
                continue
            if translate:
                chunk, complete = translate(chunk)
            if chunk.get("error"):
                raise RuntimeError(f"Model stream error: {chunk['error']}")
            backend.update({k: v for k, v in chunk.items() if k != "choices" and v is not None})
            for choice in (chunk.get("choices") or [])[:1]:
                delta = choice.get("delta") or {}
                piece = delta.get("content") or ""
                thought = delta.get("reasoning_content") or delta.get("reasoning") or ""
                moment = time.monotonic() - started
                if thought:
                    marks.setdefault("reasoning_start", moment)
                    marks["reasoning_end"] = moment
                    reasoning.append(thought)
                if piece:
                    content.append(piece)
                if piece or delta.get("tool_calls"):
                    marks.setdefault("first_visible", moment)
                if piece or thought or delta.get("tool_calls"):
                    marks.setdefault("first_token", moment)
                writing = ""
                for part in delta.get("tool_calls") or []:
                    slot = calls.setdefault(part.get("index", 0), {"id": "", "name": "", "arguments": []})
                    function = part.get("function") or {}
                    slot["id"] = part.get("id") or slot["id"]
                    slot["name"] = function.get("name") or slot["name"]
                    if function.get("arguments"):
                        slot["arguments"].append(function["arguments"])
                        writing += function["arguments"]
                if (piece or thought or writing) and on_delta(
                        "content" if piece else "reasoning" if thought else "tool", piece or thought or writing):
                    backend["finish_reason"], complete = REPETITION, True
                    break
                if choice.get("finish_reason") is not None:
                    backend["finish_reason"] = choice["finish_reason"]
        if cancel.is_set():
            raise Cancelled()
        if not complete:
            raise RuntimeError("Model stream ended before [DONE]; the reply may be truncated.")
    except (OSError, http.client.HTTPException, ValueError, AttributeError) as exc:
        if cancel.is_set():
            raise Cancelled() from exc
        raise RuntimeError(f"Local model request failed: {exc}") from exc
    finally:
        finished.set()
        connection.close()
    thoughts = "".join(reasoning)
    backend["reasoning_characters"] = len(thoughts)
    backend["reasoning_observed"] = bool(thoughts)
    return {
        "content": "".join(content),
        "reasoning": thoughts,
        "tool_calls": [{"id": slot["id"] or f"call_{uuid.uuid4().hex[:12]}", "name": slot["name"],
                        "arguments": "".join(slot["arguments"])} for _, slot in sorted(calls.items())],
        "finish_reason": backend.get("finish_reason"),
        "backend": backend,
        "marks": marks,
    }


# --------------------------------------------------------------------- tools

def _tool(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": properties, "required": required}}}


_PATH = {"type": "string", "description": "Path relative to the project folder."}
FILE_TOOLS = [
    _tool("list_files", "List files and folders under a folder (recursive).", {"path": _PATH}, []),
    _tool("read_file", "Read a text file.", {"path": _PATH, "offset": {"type": "integer"}, "limit": {"type": "integer"}},
          ["path"]),
    _tool("search_files", "Search file contents with a regular expression.",
          {"pattern": {"type": "string"}, "path": _PATH, "glob": {"type": "string"}}, ["pattern"]),
    _tool("make_directory", "Create a folder, including missing parents.", {"path": _PATH}, ["path"]),
    _tool("write_file", "Create a file, or replace one you have read in full. Parent folders are created.",
          {"path": _PATH, "content": {"type": "string", "description": "The complete file content."}},
          ["path", "content"]),
    _tool("edit_file", "Replace exact text in an existing file.",
          {"path": _PATH, "old_string": {"type": "string"}, "new_string": {"type": "string"},
           "replace_all": {"type": "boolean"}}, ["path", "old_string", "new_string"]),
    _tool("delete_file", "Delete one file (a backup is kept).", {"path": _PATH}, ["path"]),
    _tool("check_files", "Parse the files changed in this session (Python, JSON, TOML, JavaScript) for syntax errors "
          "without running them.", {}, []),
]
COMMAND_TOOL = _tool(
    "run_command", "Run a shell command from the project folder (tests, build, package install). Commands follow the "
    "user's approval setting and must finish by themselves: no servers or interactive prompts. Error output is included: "
    "do not add 2>&1 or pipes.",
    {"command": {"type": "string"}, "timeout_seconds": {"type": "integer"}, "reason": {"type": "string"}}, ["command"])
PLAN_TOOL = _tool(
    "update_plan", "Keep the task list the user sees. Send the whole list every time: when you start, and whenever a step "
    "starts or is finished.",
    {"items": {"type": "array", "items": {"type": "object", "properties": {
        "step": {"type": "string"}, "status": {"type": "string", "enum": list(memory.PLAN_STATES)}},
        "required": ["step", "status"]}}}, ["items"])
REVIEW_TOOL = _tool(
    "submit_review", "Finish the review with your verdict. Any requirement that is not met, or any must_fix issue, means "
    "fail.",
    {"verdict": {"type": "string", "enum": ["pass", "fail"]},
     "requirements": {"type": "array", "description": "Every requirement in the request, one by one.",
                      "items": {"type": "object", "properties": {
                          "requirement": {"type": "string"}, "met": {"type": "boolean"},
                          "evidence": {"type": "string",
                                       "description": "The file and code, or command output, that shows it."}},
                          "required": ["requirement", "met", "evidence"]}},
     "issues": {"type": "array", "items": {"type": "object", "properties": {
         "severity": {"type": "string", "enum": ["must_fix", "suggestion"]}, "file": {"type": "string"},
         "problem": {"type": "string"}, "fix": {"type": "string"}}, "required": ["severity", "problem"]}},
     "summary": {"type": "string"}}, ["verdict", "requirements", "issues", "summary"])
REVIEWER_TOOLS = ("list_files", "read_file", "search_files", "check_files")


def tools_for(role: str, command_mode: str) -> list[dict]:
    command = [COMMAND_TOOL] if command_mode != "off" else []
    if role == "reviewer":
        return [t for t in FILE_TOOLS if t["function"]["name"] in REVIEWER_TOOLS] + command + [REVIEW_TOOL]
    return FILE_TOOLS + [PLAN_TOOL] + command


STAGES = (
    "Work in stages, so that little is lost if you are interrupted. A small task is one stage. Split a larger one into "
    "stages that can each be tested, the most important first, and do one at a time: carry it out, then test it for real "
    "(run the program and the tests, and read the output; a test on made-up data does not show that it works), and fix "
    "what fails. Then reply without any tool call, with this as the last line:\n"
    "STAGE DONE: <what now works, and how you tested it>. NEXT: <the next stage>\n"
    "You will then be asked for the next stage. Once the whole task is finished and tested, end with ALL DONE instead.")
NEXT_STAGE = ("Go on with the next stage. Test it before you end it with a line that starts with STAGE DONE:, or with ALL DONE "
              "if nothing is left of the task.")
UNTESTED = ("You changed files in this stage but ran nothing. Run the program or its tests now and fix what fails, then end "
            "the stage again. If it cannot be run, say why.")


def stage_done(text: str) -> str | None:
    """What a reply that ends a stage says it achieved; None when the reply is the end of the whole task."""
    for line in reversed(text.strip().splitlines()[-6:]):
        line = line.strip(" \t*_#>`-")
        if line.upper().startswith("ALL DONE"):
            return None
        if line.upper().startswith("STAGE DONE"):
            return line[len("STAGE DONE"):].strip(" :*_-") or "(no details)"
    return None


def _execution(command_mode: str) -> str:
    approval = {"ask": "Each command waits for the user's approval.",
                "auto": "The user has enabled automatic approval for commands."}.get(command_mode)
    if not approval:
        return ("Running commands is disabled. Check the work by reading the files and calling check_files, and say that "
                "nothing was executed.")
    return (f"You can run commands with run_command. {approval} Use it to run tests or a build and read the output before "
            f"you claim something works. Commands run in {'cmd.exe' if os.name == 'nt' else 'sh'}.")


def system_prompt(root: Path, command_mode: str, stages: bool = False) -> str:
    return (
        f"You are a coding agent working inside one project folder on the user's {platform.system()} computer.\n"
        f"Project folder: {root}\n"
        "Use the tools to inspect and change files. Never just paste code in your reply: write it into files.\n"
        "Paths are relative to the project folder.\n"
        f"{STAGES if stages else 'Finish the whole task in one go.'}\n"
        "Unless it is a small change, first call update_plan with the steps, in an order "
        "where each step builds on the last and can be checked. Then carry out every step, marking each one done as you "
        "go: send update_plan together with the next step's first tool call, not in a reply of its own. Make reasonable decisions yourself instead of asking. Do not stop to report progress.\n"
        "Look at what exists before changing it, but do not re-read a file you have just read or written. Create the "
        "folders and complete files the task needs, with no placeholders or TODOs. Read only the files the current step needs, a "
        "few at a time. Write simple, efficient code and only "
        "what the task needs; reuse what is there. Keep each file under about 300 lines, splitting larger ones by purpose. "
        "Use edit_file for small changes; read a file in full before replacing it. Write one file per tool call.\n"
        f"{_execution(command_mode)}\n"
        "An independent reviewer may check your work against every requirement when you finish.\n"
        "When all of it is finished, reply without any tool call: a short summary of what you created or changed and how "
        "to run it. Say plainly what is not done or not verified. Only if you cannot go on without the user, start that "
        "reply with 'BLOCKED:' and say what you need.")


def harness_prompt(root: Path, requests: list[str], files: list[str], findings: str, *, stages: bool = False,
                   finished: list[str] | None = None, room: int = 1500) -> str:
    """The first message to another harness: it has instructions of its own, so only what it cannot know. `room`: how many
    characters of the first request to repeat when this is a later one."""
    parts = [f"Work only inside the project folder {root}. "
             f"{'Finish the whole task' if stages else 'Finish the whole task in one go'}, without asking questions: make "
             "reasonable decisions yourself, and check the result before you stop. An independent reviewer may check "
             "your work against every requirement. End with a short summary of what you changed and how to run it. Only "
             "if you cannot go on without the user, start that summary with 'BLOCKED:'."
             + (" Commands run in cmd.exe: there is no `head`, and `| more` waits for a key." if os.name == "nt" else "")]
    if stages:
        parts.append(STAGES)
    if requests[:-1]:
        first, *later = requests[:-1]
        parts.append("Already asked for earlier in this session, and worked on:\n" + "\n".join(
            [f"- {memory.clip(first, room)}", *(f"- {memory.clip(text, 1500)}" for text in later[-4:])]))
        if finished:
            parts.append("Stages finished so far:\n" + "\n".join(f"- {memory.clip(text, 400)}" for text in finished[-12:]))
        if files:
            parts.append("Files changed so far: " + ", ".join(files[:80]))
        if findings:
            parts.append(f"What the last review found, still open:\n{findings[:6000]}")
    parts.append(f"The task:\n{requests[-1]}")
    return "\n\n".join(parts)


def reviewer_prompt(root: Path, command_mode: str) -> str:
    return (
        f"You are a careful code reviewer on the user's {platform.system()} computer. Another developer has just carried "
        f"out a task in this project folder: {root}\n"
        "You can read files and run checks, but you cannot change files and must not change them with commands. Judge the "
        "files themselves, never the developer's summary.\n"
        f"Paths are relative to the project folder.\n{_execution(command_mode)}\n"
        "Finish by calling submit_review.")


def review_prompt(tasks: list[str], summary: str, files: list[str], commands: list[str], previous: str) -> str:
    asked = "\n\n".join(f"{i}. {task}" for i, task in enumerate(tasks, 1))
    parts = [
        f"What the user asked for (the last message is the most recent request):\n{asked}",
        f"The developer's summary (unverified):\n{summary or '(none)'}",
        "Files changed, and what they define:\n" + ("\n".join(files) or "(none)")]
    if commands:
        parts.append("Commands the developer ran:\n" + "\n".join(commands))
    if previous:
        parts.append("The previous review failed with these findings. Check that each one is really fixed, and that the "
                     f"fixes broke nothing. If the developer disagreed with a finding, judge the argument:\n{previous}")
    parts.append(
        "Judge what the code does, line by line: comments, docstrings and names only say what it is meant to do, and passing "
        "tests only show what they test. For each requirement, find the code that meets it and follow what happens to the "
        "data. If you are not sure that a requirement is met, it is not met. Never excuse one that is not met because "
        "the rest of the code makes it hard: the developer can change all of it.\n"
        "Read the changed files and call check_files; run the tests or the program if you can. Compare the work with every "
        "requirement. Look for missing files or features, placeholders, broken imports, wrong names, logic errors, "
        "unhandled errors, and code that is clearly inefficient or needlessly complicated.\n"
        "must_fix: a requirement is not met, or the code is wrong, unsafe, or clearly slow for its purpose. suggestion: "
        "everything else, such as style or taste. Do not fail the work for suggestions, or ask for things the user did "
        "not.\n"
        "Then call submit_review, listing every requirement with the evidence you saw. Where you could not run something, "
        "say so in the evidence. Pass only if every requirement is met and nothing is must_fix.")
    return "\n\n".join(parts)


def read_review(arguments: dict) -> dict:
    """A reviewer's submit_review call. The verdict must agree with the findings: one unmet requirement is a fail."""
    def rows(key: str) -> list:
        value = arguments.get(key)
        if value is None:  # some chat templates mangle a name when the list before it is empty: "issues=[],requirements"
            value = next((v for k, v in arguments.items() if k.rpartition(",")[2].strip() == key), None)
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except json.JSONDecodeError:
                value = [value] if value.strip() else []
        return [item for item in value if item] if isinstance(value, list) else []

    verdict = str(arguments.get("verdict") or "").strip().lower()
    if verdict not in ("pass", "fail"):
        raise WorkspaceError("verdict must be 'pass' or 'fail'.")
    requirements, issues = [], []
    for item in rows("requirements"):
        item = item if isinstance(item, dict) else {"requirement": item, "met": verdict == "pass"}
        met = item.get("met")
        requirements.append({"requirement": str(item.get("requirement") or "")[:500],
                             "met": met if isinstance(met, bool) else str(met).strip().lower() in ("true", "yes", "pass"),
                             "evidence": str(item.get("evidence") or "")[:800]})
    for item in rows("issues"):
        item = item if isinstance(item, dict) else {"problem": item}
        problem = str(item.get("problem") or "").strip()
        if problem:
            severity = str(item.get("severity") or "").strip().lower()
            issues.append({"severity": "suggestion" if severity in ("suggestion", "minor", "nit", "low", "optional")
                           else "must_fix", "file": str(item.get("file") or "")[:300], "problem": problem[:1500],
                           "fix": str(item.get("fix") or "")[:1500]})
    if verdict == "pass" and not requirements:
        raise WorkspaceError("List every requirement of the request with the evidence you saw, then submit again.")
    if any(not r["met"] for r in requirements) or any(i["severity"] == "must_fix" for i in issues):
        verdict = "fail"
    return {"verdict": verdict, "summary": str(arguments.get("summary") or "")[:4000], "requirements": requirements,
            "issues": issues}


def text_review(report: str) -> dict | None:
    """A verdict written as text, from a reviewer that did not use submit_review."""
    last = next((line.strip().strip("*#` ").upper() for line in reversed(report.splitlines()) if line.strip()), "")
    for verdict in ("pass", "fail"):
        if last.startswith(f"VERDICT: {verdict.upper()}"):
            return {"verdict": verdict, "summary": report[:6000], "requirements": [], "issues": []}
    return None


def findings(review: dict) -> str:
    """A review as text, for the developer and for the next reviewer."""
    lines = [review["summary"]] if review["summary"] else []
    lines += [f"- NOT MET: {r['requirement']} ({r['evidence']})" for r in review["requirements"] if not r["met"]]
    for issue in review["issues"]:
        where = f" [{issue['file']}]" if issue["file"] else ""
        fix = f" Suggested fix: {issue['fix']}" if issue["fix"] else ""
        lines.append(f"- {'MUST FIX' if issue['severity'] == 'must_fix' else 'suggestion'}{where}: {issue['problem']}{fix}")
    return "\n".join(lines) or "No details were given."


def fix_prompt(review: dict, round_no: int, rounds: int) -> str:
    return (f"An independent reviewer checked your work and it did not pass (review {round_no} of {rounds}):\n\n"
            f"{findings(review)}\n\nFix every NOT MET and MUST FIX finding. Suggestions are optional. If a finding is wrong, "
            "leave the code and explain why in your final reply. Check the result, then reply without a tool call, saying "
            "what you did about each finding.")


# --------------------------------------------------------------------- history

def repair_history(messages: list[dict]) -> list[dict]:
    """Give every tool call an answer, so a session stopped half-way can be continued."""
    answered = {m.get("tool_call_id") for m in messages if m.get("role") == "tool"}
    result: list[dict] = []
    pending: list[str] = []
    for message in messages + [{"role": "end"}]:
        if message["role"] != "tool":
            result.extend({"role": "tool", "tool_call_id": call_id,
                           "content": "Not run: the session stopped here."} for call_id in pending)
            pending = []
        if message["role"] == "end":
            break
        result.append(message)
        if message["role"] == "assistant":
            pending = [c["id"] for c in message.get("tool_calls") or [] if c["id"] not in answered]
    return result


# --------------------------------------------------------------------- sessions

def _text(payload: dict, key: str, limit: int, required: bool = True) -> str:
    value = payload.get(key)
    if value in (None, "") and not required:
        return ""
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise AgentError(f"{key} must be text of 1 to {limit} characters.")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise AgentError(f"{key} must contain valid Unicode text.") from exc
    return value.strip()


def _target(payload: dict) -> dict:
    context = payload.get("context_window") or 0  # 0 leaves the size to the service
    if type(context) is not int or (context and not 1024 <= context <= 16_777_216):
        raise AgentError("context_window must be a whole number of tokens, at least 1024.")
    return {"context_window": context, "model": _text(payload, "model", 400), "lane": _text(payload, "lane", 80, required=False),
            "reasoning_effort": _text(payload, "reasoning_effort", 32, required=False) or "default"}


def _options(payload: dict) -> dict:
    """The settings that can be chosen per message: model, GPU, thinking level, commands, verification."""
    mode = payload.get("command_mode", "ask")
    if mode not in COMMAND_MODES:
        raise AgentError("command_mode must be 'ask', 'auto', or 'off'.")
    steps = payload.get("max_steps", DEFAULT_STEPS)
    if type(steps) is not int or not 1 <= steps <= MAX_STEPS:
        raise AgentError(f"max_steps must be a whole number from 1 to {MAX_STEPS}.")
    rounds = payload.get("review_rounds", DEFAULT_ROUNDS)
    if type(rounds) is not int or not 1 <= rounds <= MAX_ROUNDS:
        raise AgentError(f"review_rounds must be a whole number from 1 to {MAX_ROUNDS}.")
    harness = payload.get("harness") or harnesses.default_for(str(payload.get("model") or ""))
    if harness not in harnesses.IDS:
        raise AgentError(f"harness must be one of: {', '.join(harnesses.IDS)}.")
    if harness != harnesses.STUDIO and not harnesses.program(harness):
        raise AgentError(f"{harnesses.name_of(harness)} is not installed. Install it, or choose another harness.")
    options = {**_target(payload), "harness": harness, "command_mode": mode, "max_steps": steps, "verify": bool(payload.get("verify", True)),
               "review_rounds": rounds, "stages": bool(payload.get("stages", False))}
    if payload.get("reviewer"):
        if not isinstance(payload["reviewer"], dict):
            raise AgentError("reviewer must be an object with model, lane and reasoning_effort.")
        options["reviewer"] = _target(payload["reviewer"])
    return options


class _Run:
    """In-memory state of an active session."""

    def __init__(self, command_mode: str = "ask") -> None:
        self.command_mode = command_mode  # can be changed while the session works
        self.cancel = threading.Event()
        self.decided = threading.Event()
        self.approval: dict | None = None
        self.decision = False
        self.live: dict = {"phase": "starting", "content": "", "reasoning": "", "tool": ""}
        self.thread: threading.Thread | None = None
        self.workspace = ""
        self.stage = "building"
        self.context: dict | None = None  # size of the conversation that is running
        self.changes = 0  # file changes made by the agent's own tools
        self.waited = 0.0  # seconds the current tool call spent waiting for the user
        self.halt = threading.Event()  # a harness has used up its steps
        self.turns = 0  # replies a harness has had from the model
        self.replies: list[dict] = []  # those that are not in the transcript yet: {"done": Event, "reply": ...}
        self.developer_context: dict | None = None
        self.touched = False  # the developer has changed something in this run
        self.warning = ""  # shown for as long as it is true
        self.warned: dict[str, float] = {}  # when each kind of warning was last put in the transcript
        self.prompt: tuple[int, int] = (0, 0)  # a harness's last request: how many messages, how many tokens

    def show(self, phase: str, **details: Any) -> None:
        self.live = {"phase": phase, "stage": self.stage, "content": "", "reasoning": "", "tool": "", "since": now(),
                     **details}


@dataclass
class _Talk:
    """One conversation with one model: the developer's (which lasts as long as the session) or a reviewer's."""
    role: str
    options: dict
    workspace: Workspace
    messages: list[dict]
    requests: list[str]  # kept word for word when the conversation is compacted
    tools: list[dict]
    steps: int
    meter: memory.Meter
    progress: memory.Progress = field(default_factory=memory.Progress)
    window: int = 0
    notes: str = ""
    commands: list[str] = field(default_factory=list)
    review: dict | None = None
    opened: int = 0  # files read and commands run: a reviewer that looked at nothing cannot pass the work
    loops: int = 0  # stuck replies in a row
    stuck: int = 0  # stuck replies in all
    crowded: bool = False  # this step's earlier tool calls have already filled the context window
    worked: bool = False  # has changed something, or planned to, since it was last asked
    harness: harnesses.Harness | None = None  # the program that does the work instead of this loop
    sent: int = 0  # how many of the messages the harness has had

    @property
    def target(self) -> dict:
        return {k: self.options.get(k) for k in ("model", "lane", "reasoning_effort", "context_window")}


@dataclass
class _Outcome:
    text: str
    finished: bool = True
    reason: str = ""  # why it did not finish
    used_tools: bool = False


def _new_state() -> dict:
    """What a session remembers between messages, besides its conversation."""
    return {"plan": [], "files": [], "unreviewed": False, "verdict": None, "findings": "", "context": None,
            "stages": [],  # what each finished stage of the work achieved
            "harness": None}  # the outside harness that worked last: {"id", "session", "sent"}


class CodingAgent:
    def __init__(self, data_dir: Path, *, validate: Callable, prepare: Callable, complete: Callable,
                 record_tool: Callable, relay: Callable | None = None, window: Callable | None = None,
                 traffic: Callable | None = None,
                 protected: tuple[Path, ...] = (), private: tuple[Path, ...] = ()):
        self.path = data_dir / "coding_agent.sqlite3"
        self.backups = data_dir / "coding_agent_backups"
        self._validate, self._prepare, self._complete, self._record_tool = validate, prepare, complete, record_tool
        self._relay, self._window = relay, window  # for harnesses: pass on a model request; load the model, get its size
        self._traffic = traffic or (lambda *_a, **_k: nullcontext(({}, lambda pid: None)))  # follows internet connections
        self._homes = data_dir / "coding_harnesses"
        self._protected, self._private = protected, private
        self._lock = threading.Lock()
        self._active: dict[str, _Run] = {}
        self._closed = False
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Held open until `stop`. SQLite merges its whole log into the database whenever the last connection closes, and
        # every query here opens its own: that cost 0.1 to 0.5 s per write.
        self._anchor = sqlite3.connect(self.path, timeout=30, check_same_thread=False)
        self._anchor.execute("PRAGMA journal_mode = WAL").fetchone()
        with self._db() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS coding_sessions (
                id TEXT PRIMARY KEY, created_at TEXT NOT NULL, updated_at TEXT NOT NULL, status TEXT NOT NULL,
                title TEXT NOT NULL, workspace TEXT NOT NULL, request TEXT NOT NULL, messages TEXT NOT NULL,
                project_id TEXT, agent_session_id TEXT, result TEXT, error TEXT)""")
            db.execute("""CREATE TABLE IF NOT EXISTS coding_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL, created_at TEXT NOT NULL,
                kind TEXT NOT NULL, payload TEXT NOT NULL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS coding_changes (
                id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL, created_at TEXT NOT NULL,
                op TEXT NOT NULL, path TEXT NOT NULL, backup TEXT, before_sha TEXT, after_sha TEXT, undone_at TEXT)""")
            # Separate tables, so a Studio from before they existed can still open this database.
            db.execute("CREATE TABLE IF NOT EXISTS coding_state (session_id TEXT PRIMARY KEY, state TEXT NOT NULL)")
            db.execute("""CREATE TABLE IF NOT EXISTS coding_archive (
                id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL, created_at TEXT NOT NULL,
                role TEXT NOT NULL, messages TEXT NOT NULL)""")
            db.execute("CREATE INDEX IF NOT EXISTS idx_coding_events ON coding_events(session_id, id)")
            db.execute("CREATE INDEX IF NOT EXISTS idx_coding_changes ON coding_changes(session_id, id)")
            db.execute("UPDATE coding_sessions SET status = 'interrupted', updated_at = ?, error = ? "
                       "WHERE status IN (?, ?, ?)", (now(), "Studio stopped before the session finished.", *ACTIVE))
        self._anchor.execute("SELECT COUNT(*) FROM coding_sessions").fetchone()  # only a read attaches it to the log

    @contextmanager
    def _db(self, durable: bool = False):
        """`durable`: wait for the disk, so that the record survives a power cut. Only the file-change journal needs it;
        everything else survives a crash of Studio regardless, and waiting took longer than most tool calls."""
        with closing(sqlite3.connect(self.path, timeout=30)) as db, db:
            db.execute(f"PRAGMA synchronous = {'FULL' if durable else 'NORMAL'}")
            db.row_factory = sqlite3.Row
            yield db

    # ------------------------------------------------------------- queries
    def _row(self, session_id: str) -> sqlite3.Row:
        with self._db() as db:
            row = db.execute("SELECT * FROM coding_sessions WHERE id = ?", (session_id,)).fetchone()
        if row is None:
            raise AgentError("Coding session not found.", 404)
        return row

    @staticmethod
    def _summary(row: sqlite3.Row) -> dict:
        return {"id": row["id"], "title": row["title"], "status": row["status"], "workspace": row["workspace"],
                "created_at": row["created_at"], "updated_at": row["updated_at"], "project_id": row["project_id"],
                "request": json.loads(row["request"]), "result": json.loads(row["result"] or "null"),
                "error": row["error"]}

    def recent(self, limit: int = 30) -> list[dict]:
        with self._db() as db:
            rows = db.execute("SELECT * FROM coding_sessions ORDER BY updated_at DESC LIMIT ?", (limit,)).fetchall()
        return [self._summary(row) for row in rows]

    def reviews(self) -> list[dict]:
        """Every review, oldest first."""
        with self._db() as db:
            rows = db.execute("SELECT session_id, created_at, payload FROM coding_events WHERE kind = 'review' "
                              "ORDER BY id").fetchall()
        found = [(row, json.loads(row["payload"])) for row in rows]
        return [{"session_id": row["session_id"], "created_at": row["created_at"], "verdict": review["verdict"],
                 "round": review.get("round", 1)} for row, review in found]

    def harnesses(self) -> dict[str, str]:
        """The harness each session was last sent to."""
        with self._db() as db:
            rows = db.execute("SELECT id, request FROM coding_sessions").fetchall()
        return {row["id"]: json.loads(row["request"]).get("harness") or harnesses.STUDIO for row in rows}

    def get(self, session_id: str, after: int = 0) -> dict:
        row = self._row(session_id)
        with self._db() as db:
            events = db.execute("SELECT * FROM coding_events WHERE session_id = ? AND id > ? ORDER BY id LIMIT 500",
                                (session_id, after)).fetchall()
            changes = db.execute("SELECT id, op, path, created_at, undone_at FROM coding_changes WHERE session_id = ? "
                                 "ORDER BY id", (session_id,)).fetchall()
        run = self._active.get(session_id)
        state = self._state(session_id)
        return {**self._summary(row),
                "plan": state["plan"],
                "context": (run.context if run else None) or state["context"],
                "events": [{"id": e["id"], "kind": e["kind"], "created_at": e["created_at"],
                            **json.loads(e["payload"])} for e in events],
                "changes": [dict(c) for c in changes],
                "active": run is not None,
                "command_mode": run.command_mode if run else json.loads(row["request"]).get("command_mode", "ask"),
                "live": dict(run.live) if run else None,
                "warning": run.warning if run else "",
                "approval": dict(run.approval) if run and run.approval else None}

    def read(self, session_id: str, path: str) -> dict:
        """A file of the session's project, for the dashboard viewer."""
        row = self._row(session_id)
        workspace = Workspace(Path(row["workspace"]), self.backups / session_id, lambda _change: None)
        workspace.read_limit = 200_000
        try:
            return {"path": path, "content": workspace.read_file(path)}
        except (WorkspaceError, OSError) as exc:
            raise AgentError(str(exc), 404) from exc

    def tree(self, session_id: str) -> dict:
        row = self._row(session_id)
        try:
            return {"workspace": row["workspace"],
                    "listing": Workspace(Path(row["workspace"]), self.backups / session_id, lambda _c: None).list_files()}
        except (WorkspaceError, OSError) as exc:
            raise AgentError(str(exc), 404) from exc

    # ------------------------------------------------------------- commands
    def _check_start(self, workspace: str, options: dict) -> None:
        if self._closed:
            raise AgentError("Studio is shutting down.", 503)
        if len(self._active) >= MAX_ACTIVE:
            raise AgentError(f"{MAX_ACTIVE} coding sessions are already running. Wait for one or cancel it.", 409)
        folder = Path(workspace)
        for run in self._active.values():
            other = Path(run.workspace)
            if folder == other or folder in other.parents or other in folder.parents:
                raise AgentError("Another session is working in this folder. Two agents must not edit the same files.", 409)
        self._validate(options)

    def start(self, payload: dict) -> dict:
        task = _text(payload, "task", 20_000)
        options = _options(payload)
        project_id = _text(payload, "project_id", 200, required=False)
        try:
            # validate everything that does not need the folder first, so a refused request creates nothing
            self._validate(options)
            root = open_project_folder(payload.get("workspace"), bool(payload.get("create_folder")),
                                       self._protected, self._private)
        except WorkspaceError as exc:
            raise AgentError(str(exc)) from exc
        with self._lock:
            self._check_start(str(root), options)
            attribution = self._prepare(root, {**options, "project_id": project_id})
            session_id = uuid.uuid4().hex
            stamp = now()
            request = {**options, "task": task, "source": SOURCE}
            with self._db() as db:
                db.execute("INSERT INTO coding_sessions VALUES (?, ?, ?, 'running', ?, ?, ?, '[]', ?, ?, NULL, NULL)",
                           (session_id, stamp, stamp, task.splitlines()[0][:100], str(root), json.dumps(request),
                            attribution.get("project_id"), attribution.get("agent_session_id")))
            self._launch(session_id, task, options)
        return self.get(session_id)

    def follow_up(self, session_id: str, payload: dict) -> dict:
        message = _text(payload, "message", 20_000)
        row = self._row(session_id)
        previous = json.loads(row["request"])
        if "review_rounds" not in previous:
            previous.pop("max_steps", None)  # a session from before this limit was raised
        previous.setdefault("harness", harnesses.STUDIO)  # a session from before there was a choice
        options = _options({**previous, **{k: v for k, v in payload.items() if k != "message"}})
        with self._lock:
            if session_id in self._active:
                raise AgentError("This session is still working.", 409)
            try:
                root = open_project_folder(row["workspace"], False, self._protected, self._private)
            except WorkspaceError as exc:
                raise AgentError(str(exc)) from exc
            self._check_start(str(root), options)
            if row["status"] == "interrupted":  # Studio died, so nothing was noted at the end of that run
                state, changed = self._state(session_id), self._changed_files(session_id)
                if changed:
                    state.update(files=sorted({*state["files"], *changed})[:500], unreviewed=True, verdict=None)
                    self._save_state(session_id, state)
            request = {**previous, **options}
            if "reviewer" not in options:
                request.pop("reviewer", None)
            with self._db() as db:
                db.execute("UPDATE coding_sessions SET status = 'running', updated_at = ?, request = ?, error = NULL "
                           "WHERE id = ?", (now(), json.dumps(request), session_id))
            self._launch(session_id, message, options)
        return self.get(session_id)

    def _launch(self, session_id: str, message: str, options: dict) -> None:
        run = _Run(options["command_mode"])
        run.workspace = self._row(session_id)["workspace"]
        self._event(session_id, "user", {"text": message, "model": options["model"], "lane": options["lane"],
                                          "reasoning_effort": options["reasoning_effort"],
                                          "harness": options["harness"]})
        run.thread = threading.Thread(target=self._run, args=(session_id, run, message, options),
                                      name=f"coding-agent-{session_id[:8]}", daemon=True)
        self._active[session_id] = run
        run.thread.start()

    def cancel(self, session_id: str) -> dict:
        self._row(session_id)
        run = self._active.get(session_id)
        if run:
            run.cancel.set()
            run.decided.set()
            with self._db() as db:  # never overwrite a final status the worker has just written
                db.execute("UPDATE coding_sessions SET status = 'cancel_requested', updated_at = ? "
                           "WHERE id = ? AND status IN ('running', 'waiting_approval')", (now(), session_id))
        return self.get(session_id)

    def approve(self, session_id: str, payload: dict) -> dict:
        self._row(session_id)
        approve = payload.get("approve")
        if type(approve) is not bool:
            raise AgentError("approve must be true or false.")
        run = self._active.get(session_id)
        with self._lock:
            pending = run.approval if run else None
            if not pending or payload.get("approval_id") != pending["id"]:
                raise AgentError("That command is no longer waiting for approval.", 409)
            run.decision, run.approval = approve, None
            run.decided.set()
        return self.get(session_id)

    def set_commands(self, session_id: str, payload: dict) -> dict:
        """Change whether a session's commands wait for approval, also while it works. A command that is waiting now is
        run ("auto") or rejected ("off")."""
        mode = payload.get("command_mode")
        if mode not in COMMAND_MODES:
            raise AgentError("command_mode must be 'ask', 'auto', or 'off'.")
        with self._lock:
            request = {**json.loads(self._row(session_id)["request"]), "command_mode": mode}
            with self._db() as db:
                db.execute("UPDATE coding_sessions SET request = ? WHERE id = ?", (json.dumps(request), session_id))
            run = self._active.get(session_id)
            if run:
                run.command_mode = mode
                if run.approval and mode != "ask":
                    run.decision, run.approval = mode == "auto", None
                    run.decided.set()
        return self.get(session_id)

    def undo(self, session_id: str) -> dict:
        """Put the project folder back as it was before this session, newest change first."""
        row = self._row(session_id)
        with self._lock:
            if session_id in self._active:
                raise AgentError("Cancel the session before undoing its changes.", 409)
            folder = Path(row["workspace"])
            for run in self._active.values():
                other = Path(run.workspace)
                if folder == other or folder in other.parents or other in folder.parents:
                    raise AgentError("Another session is working in this folder. Wait for it before undoing.", 409)
            workspace = Workspace(Path(row["workspace"]), self.backups / session_id, lambda _change: None)
            with self._db() as db:
                changes = db.execute("SELECT * FROM coding_changes WHERE session_id = ? AND undone_at IS NULL "
                                     "ORDER BY id DESC", (session_id,)).fetchall()
            kept: list[dict] = []
            reverted = 0
            blocked: set[str] = set()
            for change in changes:
                if change["path"] in blocked:
                    continue  # an older version must not replace the newer content we just decided to keep
                try:
                    outcome = workspace.undo(dict(change))
                except (WorkspaceError, OSError) as exc:
                    outcome = str(exc)
                if outcome == "undone":
                    reverted += 1
                    with self._db() as db:
                        db.execute("UPDATE coding_changes SET undone_at = ? WHERE id = ?", (now(), change["id"]))
                else:
                    blocked.add(change["path"])
                    kept.append({"path": change["path"], "reason": outcome})
        state = self._state(session_id)
        state.update(files=sorted({k["path"] for k in kept}), unreviewed=bool(kept), verdict=None, findings="")
        self._save_state(session_id, state)
        text = f"Undo: {reverted} change(s) reverted."
        if kept:
            text += " Left as they are: " + "; ".join(f"{k['path']} ({k['reason']})" for k in kept)
        self._event(session_id, "note", {"text": text, "level": "warn" if kept else "info"})
        return {**self.get(session_id), "undo": {"reverted": reverted, "kept": kept}}

    def stop(self) -> None:
        with self._lock:
            self._closed = True
            runs = list(self._active.values())
        for run in runs:
            run.cancel.set()
            run.decided.set()
        deadline = time.monotonic() + 10
        for run in runs:
            if run.thread:
                run.thread.join(max(0.0, deadline - time.monotonic()))
        self._anchor.close()

    # ------------------------------------------------------------- persistence
    def _event(self, session_id: str, kind: str, payload: dict) -> None:
        with self._db() as db:
            db.execute("INSERT INTO coding_events (session_id, created_at, kind, payload) VALUES (?, ?, ?, ?)",
                       (session_id, now(), kind, json.dumps(payload, ensure_ascii=False, default=str)))

    def _set(self, session_id: str, **fields: Any) -> None:
        names = ", ".join(f"{name} = ?" for name in fields)
        with self._db() as db:
            db.execute(f"UPDATE coding_sessions SET {names}, updated_at = ? WHERE id = ?",
                       (*fields.values(), now(), session_id))

    def _state(self, session_id: str) -> dict:
        with self._db() as db:
            row = db.execute("SELECT state FROM coding_state WHERE session_id = ?", (session_id,)).fetchone()
        return {**_new_state(), **(json.loads(row["state"]) if row else {})}

    def _save_state(self, session_id: str, state: dict) -> None:
        with self._db() as db:
            db.execute("INSERT OR REPLACE INTO coding_state VALUES (?, ?)",
                       (session_id, json.dumps(state, ensure_ascii=False)))

    def _journal(self, session_id: str, change: dict) -> None:
        with self._db(durable=True) as db:
            db.execute("INSERT INTO coding_changes (session_id, created_at, op, path, backup, before_sha, after_sha) "
                       "VALUES (?, ?, ?, ?, ?, ?, ?)", (session_id, now(), change["op"], change["path"],
                                                        change["backup"], change["before_sha"], change["after_sha"]))

    def _requests(self, session_id: str) -> list[str]:
        """Everything the user has asked for in this session, in order."""
        with self._db() as db:
            rows = db.execute("SELECT payload FROM coding_events WHERE session_id = ? AND kind = 'user' ORDER BY id",
                              (session_id,)).fetchall()
        return [json.loads(row["payload"])["text"] for row in rows]

    def _changed_files(self, session_id: str) -> list[str]:
        with self._db() as db:
            rows = db.execute("SELECT DISTINCT path FROM coding_changes WHERE session_id = ? AND op != 'mkdir' "
                              "AND undone_at IS NULL ORDER BY path", (session_id,)).fetchall()
        return [row["path"] for row in rows]

    def _checks(self, session_id: str, workspace: Workspace) -> list[dict]:
        """The harness's own check of what was written, independent of what the model claims."""
        results = []
        for name in self._changed_files(session_id):
            path = workspace.root / name
            if path.is_file():
                problem = syntax_check(path)
                if problem is not None:
                    results.append({"path": name, "ok": not problem, "error": problem or None})
        return results

    # ------------------------------------------------------------- the loop
    def _run(self, session_id: str, run: _Run, message: str, options: dict) -> None:
        row = self._row(session_id)
        status, error = "failed", None
        result: dict[str, Any] = {}
        state = self._state(session_id)

        def journal(change: dict) -> None:
            self._journal(session_id, change)
            run.changes += 1

        workspace = Workspace(Path(row["workspace"]), self.backups / session_id, journal)
        meta = {"session_id": session_id, "project_id": row["project_id"],
                "agent_session_id": row["agent_session_id"]}
        close: list[Callable[[], None]] = []
        talk = outcome = None
        try:
            system = {"role": "system", "content": system_prompt(workspace.root, options["command_mode"],
                                                                 options.get("stages", False))}
            earlier = [m for m in repair_history(json.loads(row["messages"])) if m["role"] != "system"]
            talk = self._talk("developer", options, workspace, [system, *earlier, {"role": "user", "content": message}],
                              self._requests(session_id), options["max_steps"])
            if options["harness"] == harnesses.STUDIO:
                state["harness"] = None  # what another harness remembers is out of date from here on
            else:
                self._hire(session_id, run, state, talk, meta, close)
            outcome, changed = self._build(session_id, run, state, talk, meta)
            if options.get("stages"):
                outcome, changed = self._stages(session_id, run, state, talk, meta, outcome, changed)
            used_tools, verdict, round_no, rounds = outcome.used_tools, None, 0, options["review_rounds"]
            # work an earlier message left unreviewed is reviewed too, once this one ends
            due = changed or (state["unreviewed"] and state["verdict"] != "fail")
            while outcome.finished and options["verify"] and due and not self._broken(session_id, workspace):
                round_no += 1
                review = self._review(session_id, run, state, talk, outcome.text, meta, round_no, rounds)
                verdict = review["verdict"]
                state.update(verdict=verdict, unreviewed=verdict != "pass",
                             findings="" if verdict == "pass" else findings(review))
                self._save_state(session_id, state)
                result.update(review=findings(review), verdict=verdict, rounds=round_no)
                if verdict != "fail" or round_no >= rounds:
                    # the follow-up conversation must know what the reviewer found
                    talk.messages += [{"role": "user", "content": "An independent reviewer checked your work. Verdict: "
                                       f"{verdict}.\n{findings(review)[:6000]}"},
                                      {"role": "assistant", "content": "Noted."}]
                    self._save_messages(session_id, talk)
                    break
                run.stage = f"fixing what review {round_no} found"
                talk.messages.append({"role": "user", "content": fix_prompt(review, round_no, rounds),
                                      memory.REVIEW_TAG: True})
                outcome, _ = self._build(session_id, run, state, talk, meta)
            result["summary"] = outcome.text
            result["checks"] = self._checks(session_id, workspace)
            broken = [c["path"] for c in result["checks"] if not c["ok"]]
            unfinished = [i["step"] for i in state["plan"] if i["status"] != "done"]
            if not outcome.finished:
                error = outcome.reason
            elif broken:
                error = f"Syntax errors remain in: {', '.join(broken)}"
            elif options["verify"] and verdict == "fail":
                error = f"The reviewer still reports problems after {round_no} review(s)."
            elif options["verify"] and verdict == "error":
                error = f"The review could not run: {result['review']}"
            elif options["verify"] and verdict == "unclear":
                error = "The reviewer did not give a clear verdict, so the work is not confirmed."
            elif options["verify"] and state["unreviewed"] and state["verdict"] == "fail":
                error = "The last review's findings are still open."
            elif not options["verify"] and talk.worked and unfinished and not talk.harness:
                error = f"{len(unfinished)} step(s) of the task list are still open."
            status = "incomplete" if error else "completed"
            if not used_tools:
                self._event(session_id, "note", {
                    "level": "warn", "text": "The model replied without using any tool, so no files were read or "
                    "changed. If you asked for changes, try a model that supports tool calling."})
        except (Cancelled, harnesses.Stopped):
            status = "cancelled"
        except (AgentError, harnesses.HarnessError) as exc:
            error = str(exc)
            if isinstance(exc, harnesses.HarnessError):
                state["harness"] = None  # it may be its memory that is full: a follow-up starts it afresh
        except Exception as exc:  # noqa: BLE001 - a session must always reach a final state
            LOGGER.exception("Coding session %s failed", session_id)
            error = str(exc) or type(exc).__name__
        finally:
            for step in reversed(close):
                try:
                    step()
                except Exception:  # noqa: BLE001 - the session must still get its final state
                    LOGGER.exception("Coding session %s: could not stop its harness", session_id)
            try:
                if error:
                    self._event(session_id, "note", {"text": error, "level": "error" if status == "failed" else "warn"})
                    blocked = outcome and outcome.text.upper().startswith("BLOCKED")
                    if talk and run.touched and options["verify"] and state["verdict"] is None and not blocked:
                        self._review_unfinished(session_id, run, state, talk, meta, error, result)
                elif status == "cancelled":
                    self._event(session_id, "note", {"text": "Cancelled.", "level": "warn"})
                state["context"] = run.developer_context or run.context or state["context"]  # what a follow-up starts with
                self._save_state(session_id, state)
                self._set(session_id, status=status, error=error, result=json.dumps(result, ensure_ascii=False))
            finally:
                with self._lock:
                    self._active.pop(session_id, None)

    @staticmethod
    def _talk(role: str, options: dict, workspace: Workspace, messages: list[dict], requests: list[str],
              steps: int) -> _Talk:
        tools = tools_for(role, options["command_mode"])
        return _Talk(role, options, workspace, messages, requests, tools, steps, memory.Meter(len(json.dumps(tools))))

    def _save_messages(self, session_id: str, talk: _Talk) -> None:
        if talk.role == "developer":
            self._set(session_id, messages=json.dumps(talk.messages, ensure_ascii=False))

    def _broken(self, session_id: str, workspace: Workspace) -> list[dict]:
        return [c for c in self._checks(session_id, workspace) if not c["ok"]]

    def _build(self, session_id: str, run: _Run, state: dict, talk: _Talk, meta: dict) -> tuple[_Outcome, bool]:
        """The developer works until it is done, and fixes files that do not parse. Returns (outcome, changed anything)."""
        before, made = talk.workspace.fingerprint(), run.changes
        talk.worked = False
        changed = False
        try:
            outcome = self._converse(session_id, run, state, talk, meta)
            for _attempt in range(2):
                broken = self._broken(session_id, talk.workspace) if outcome.finished else []
                if not broken:
                    break
                problems = "\n".join(f"{c['path']}: {c['error']}" for c in broken)
                talk.messages.append({"role": "user", "content": f"These files do not parse. Fix them:\n{problems}",
                                      memory.NUDGE_TAG: True})
                outcome = self._converse(session_id, run, state, talk, meta)
        finally:  # also after Stop or an error: the next message must know there is unreviewed work
            after = talk.workspace.fingerprint()
            touched = {name for name in {**before, **after} if before.get(name) != after.get(name)} \
                if before is not None and after is not None else set()
            changed = bool(touched) or run.changes > made
            if changed:
                run.touched = True
                state.update(files=sorted({*state["files"], *touched, *self._changed_files(session_id)})[:500],
                             unreviewed=True, verdict=None)
                self._save_state(session_id, state)
        return outcome, changed

    def _stages(self, session_id: str, run: _Run, state: dict, talk: _Talk, meta: dict, outcome: _Outcome,
                changed: bool) -> tuple[_Outcome, bool]:
        """After the first stage: the others, one at a time, until the developer says that nothing is left."""
        ever_used, commands, nudged, more = outcome.used_tools, [], False, changed
        for number in range(1, MAX_STAGES + 1):
            done = stage_done(outcome.text) if outcome.finished else None
            if done is None:
                break
            untested = more and talk.commands == commands and run.command_mode != "off"
            if untested and not nudged:
                nudged, message = True, UNTESTED
            elif not outcome.used_tools and not nudged:
                outcome = _Outcome(outcome.text, False, "The agent ended a stage without doing anything. Press Continue to "
                                   "go on.", ever_used)
                break
            else:
                nudged, message = False, NEXT_STAGE
                state["stages"] = [*state["stages"], done][-30:]
                self._save_state(session_id, state)
                self._event(session_id, "note", {"level": "ok", "text": f"Stage finished: {memory.clip(done, 600)}"})
                run.turns = 0
                run.halt.clear()
            run.stage = f"stage {len(state['stages']) + 1}"
            commands = list(talk.commands)
            talk.messages.append({"role": "user", "content": message, memory.NUDGE_TAG: True})
            outcome, more = self._build(session_id, run, state, talk, meta)
            changed, ever_used = changed or more, ever_used or outcome.used_tools
        else:
            if stage_done(outcome.text) is not None:
                outcome = _Outcome(outcome.text, False, f"Stopped after {MAX_STAGES} stages. Press Continue to go on.")
        run.stage = "building"
        outcome.used_tools = outcome.used_tools or ever_used
        return outcome, changed

    def _review_unfinished(self, session_id: str, run: _Run, state: dict, talk: _Talk, meta: dict, why: str,
                           result: dict) -> None:
        """Look at the work of a run that stopped early, so that the user and the next run know where it stands. Whatever
        the reviewer says, the session stays unfinished."""
        if run.cancel.is_set() or self._closed:
            return
        self._event(session_id, "note", {"level": "info", "text": "Reviewing the unfinished work, to see what is left."})
        said = next((m["content"] for m in reversed(talk.messages) if m["role"] == "assistant" and m.get("content")), "")
        try:
            review = self._review(session_id, run, state, talk, "The developer was stopped before finishing: "
                                  f"{memory.clip(why, 500)}\nFiles may be half-edited. List what is not done as a requirement "
                                  f"that is not met.\nWhat it said last: {memory.clip(said, 2000) or '(nothing)'}", meta, 1, 1)
        except Cancelled:
            return
        verdict = review["verdict"]
        state.update(unreviewed=True, verdict="fail" if verdict == "fail" else None,
                     findings=findings(review) if verdict == "fail" else "")
        result.update(review=findings(review), verdict=verdict, rounds=1, unfinished=True)
        if verdict == "fail":
            talk.messages += [{"role": "user", "content": "An independent reviewer checked your unfinished work. Verdict: "
                               f"fail.\n{findings(review)[:6000]}"}, {"role": "assistant", "content": "Noted."}]
            self._save_messages(session_id, talk)

    def _review(self, session_id: str, run: _Run, state: dict, developer: _Talk, summary: str, meta: dict,
                round_no: int, rounds: int) -> dict:
        """One independent, read-only check in a fresh conversation. Never raises except when cancelled."""
        options = {**developer.options, **developer.options.get("reviewer", {}), "command_mode": run.command_mode}
        same = options["model"] == developer.options["model"]
        name = options["model"].rsplit("/", 1)[-1].removesuffix(".gguf")
        run.stage = f"review {round_no} of {rounds}"
        self._event(session_id, "note", {"level": "info", "text": f"Review {round_no} of {rounds} by {name}"
                                         + (" (the same model, in a fresh conversation)." if same else ".")})
        # its own view of the folder: what the developer has read is not what the reviewer has read
        workspace = Workspace(developer.workspace.root, self.backups / session_id, lambda _change: None)
        prompt = review_prompt(self._requests(session_id), summary,
                               [workspace.outline(path) for path in state["files"][:150]], developer.commands,
                               state["findings"] if round_no > 1 else "")
        talk = self._talk("reviewer", options, workspace,
                          [{"role": "system", "content": reviewer_prompt(workspace.root, options["command_mode"])},
                           {"role": "user", "content": prompt}], [prompt], REVIEW_STEPS)
        try:
            outcome = self._converse(session_id, run, state, talk, meta)
            review = talk.review or {"verdict": "unclear", "summary": outcome.text or outcome.reason,
                                     "requirements": [], "issues": []}
        except Cancelled:
            raise
        except Exception as exc:  # noqa: BLE001 - the work is kept; it is just not confirmed
            LOGGER.warning("Review of coding session %s failed: %s", session_id, exc)
            review = {"verdict": "error", "summary": str(exc) or type(exc).__name__, "requirements": [], "issues": []}
        self._event(session_id, "review", {**review, "round": round_no, "rounds": rounds, "model": name,
                                           "same_model": same})
        return review

    # ------------------------------------------------------------- one conversation
    def _ask(self, session_id: str, run: _Run, state: dict, talk: _Talk, meta: dict) -> dict:
        """One model turn, on a prompt that fits."""
        run.show("thinking", role=talk.role, model=talk.options["model"])

        echo = memory.Echo()
        # thinking is where models get stuck, so the reply after a stuck one goes without it, and after two they all do
        target = {**talk.target, "reasoning_effort": "off"} if talk.loops or talk.stuck >= 2 else talk.target
        most = REVIEW_REPLY_TOKENS if talk.role == "reviewer" else 32_768

        def on_delta(kind: str, text: str) -> bool:
            run.live["phase"] = {"content": "writing", "reasoning": "thinking", "tool": "writing a tool call"}[kind]
            run.live[kind] = (run.live[kind] + text)[-6000:]
            return echo.heard(kind, text)

        def build(window: int) -> tuple[list[dict], int]:
            talk.window = window
            talk.workspace.read_limit = max(4000, min(60_000, int(window * 0.15 * talk.meter.ratio)))
            if talk.meter.tokens(talk.messages) > memory.prompt_limit(window):
                self._shrink(session_id, state, talk)
            sent = memory.outgoing(talk.messages)
            used = talk.meter.sending(sent)
            return sent, max(1024, min(most, window - used - 256))

        for attempt in (1, 2):
            try:
                reply = self._complete(target, build, talk.tools, on_delta, run.cancel, {**meta, "role": talk.role})
                break
            except RuntimeError as exc:
                if attempt == 2 or "context" not in str(exc).lower() or "exceed" not in str(exc).lower():
                    raise
                talk.meter.ratio = max(memory.MIN_RATIO, talk.meter.ratio * 0.7)  # it was longer than we thought
                self._shrink(session_id, state, talk)
        usage = reply.get("usage") or {}
        talk.meter.reported(usage.get("input_tokens"))
        used = (usage.get("input_tokens") or talk.meter.tokens(talk.messages)) + (usage.get("output_tokens") or 0)
        wrote = usage.get("output_tokens") or 0
        run.context = {"used": used, "window": talk.window, "role": talk.role,
                       "compacts_at": memory.prompt_limit(talk.window),
                       "parts": memory.filling(memory.outgoing(talk.messages), talk.tools, None, used - wrote, wrote)}
        if talk.role == "developer":
            run.developer_context = run.context
        return reply

    def _shrink(self, session_id: str, state: dict, talk: _Talk, keep_tail: bool = True) -> None:
        """Replace the conversation with a summary. The original is kept in the database."""
        window = talk.window or 16_384
        before = talk.meter.tokens(talk.messages)
        facts: dict[str, Any] = {"commands": talk.commands, "notes": talk.notes}
        if talk.role == "developer":
            facts.update(plan=state["plan"], findings=state["findings"],
                         files=[talk.workspace.outline(path) for path in
                                sorted({*state["files"], *self._changed_files(session_id)})])
        for tail in ((True, False) if keep_tail else (False,)):
            shorter = memory.compact(talk.messages, window, talk.meter.ratio, talk.requests, keep_tail=tail, **facts)
            after = talk.meter.tokens(shorter)
            if after <= memory.prompt_limit(window) * 0.75:
                break
        if after > memory.prompt_limit(window):
            raise AgentError(f"The request does not fit this model's {window}-token context window. Load the model with a "
                             "larger context.")
        with self._db() as db:
            db.execute("INSERT INTO coding_archive (session_id, created_at, role, messages) VALUES (?, ?, ?, ?)",
                       (session_id, now(), talk.role, json.dumps(talk.messages, ensure_ascii=False)))
        talk.messages[:] = shorter
        talk.progress.compacted()
        self._save_messages(session_id, talk)
        self._event(session_id, "compaction", {"role": talk.role, "before": before, "after": after, "window": window,
                                               "notes": talk.notes})

    def _compact(self, session_id: str, run: _Run, state: dict, talk: _Talk, meta: dict, keep_tail: bool = True) -> None:
        """Compact, after asking the model for hand-off notes while it can still see everything."""
        run.show("writing notes to free up context", role=talk.role)
        prompt = memory.outgoing([*talk.messages, {"role": "user", "content": memory.NOTES_REQUEST}])
        if talk.meter.tokens(prompt) + 2000 < talk.window:
            try:
                reply = self._complete({**talk.target, "reasoning_effort": "off"}, lambda _window: (prompt, 1200),
                                       talk.tools, lambda _kind, _text: None, run.cancel, {**meta, "role": talk.role})
                talk.notes = reply["content"].strip() or talk.notes
            except Cancelled:
                raise
            except Exception as exc:  # noqa: BLE001 - the facts alone are enough to carry on
                LOGGER.warning("Coding session %s: no hand-off notes (%s)", session_id, exc)
        self._shrink(session_id, state, talk, keep_tail)

    # ------------------------------------------------------------- another harness as the developer
    def _hire(self, session_id: str, run: _Run, state: dict, talk: _Talk, meta: dict,
              close: list[Callable[[], None]]) -> None:
        """Start the chosen harness. `close` collects what has to be stopped at the end."""
        options, key = talk.options, talk.options["harness"]
        run.show("loading the model", role="developer", model=options["model"])
        talk.window = self._window(talk.target)
        if run.cancel.is_set():
            raise Cancelled()
        if talk.window < harnesses.MIN_WINDOW:
            raise AgentError(f"{harnesses.name_of(key)} needs a context window of at least {harnesses.MIN_WINDOW:,} tokens, "
                             f"and the model is loaded with {talk.window:,}. Choose a larger size, or the Studio harness.")
        run.show(f"starting {harnesses.name_of(key)}", role="developer", model=options["model"])
        model = re.sub(r"[^\w.-]+", "-", options["model"].rsplit("/", 1)[-1].removesuffix(".gguf"))

        def answer(api: str, body: dict, raw: Callable[[bytes], None]) -> dict:
            body = harnesses.tidy(api, body)
            tools = body.get("tools") or []
            working = len(tools) >= 3  # not one of its side questions, such as a title for the conversation
            if working:
                run.turns += 1
                if run.turns > talk.steps:
                    run.halt.set()
                    raise AgentError("The step limit is reached.", 429)
                run.show("thinking", role="developer", model=options["model"])
                turn: dict[str, Any] = {"done": threading.Event(), "reply": None}
                run.replies.append(turn)
            else:
                asked = int(len(json.dumps(body.get("messages") or [])) / memory.CHARS_PER_TOKEN)
                freeing = asked > talk.window * 0.25  # a side question about the whole conversation: a summary of it
                if freeing:
                    run.show("freeing up memory", role="developer", model=options["model"])

            def on_delta(kind: str, text: str) -> None:
                if working:
                    run.live["phase"] = {"content": "writing", "reasoning": "thinking",
                                         "tool": "writing a tool call"}[kind]
                    run.live[kind] = (run.live[kind] + text)[-6000:]

            try:
                reply = self._relay(talk.target, api, body, on_delta, run.cancel, {**meta, "role": "developer", "harness": key}, raw)
            except BaseException as exc:
                if working:
                    run.replies.remove(turn)
                elif freeing and isinstance(exc, Exception) and not run.cancel.is_set():
                    self._memory_warning(session_id, run, "failed", f"{harnesses.name_of(key)} could not free up its memory "
                                         f"({self._fill(run)}). If this keeps failing, the run will stop when it is full. "
                                         f"Reason: {memory.clip(str(exc), 500)}")
                raise
            if working:
                usage = reply.get("usage") or {}
                read, wrote = usage.get("input_tokens") or 0, usage.get("output_tokens") or 0
                talk.window = reply.get("context_window") or talk.window
                run.context = run.developer_context = {"used": read + wrote, "window": talk.window, "role": "developer", "compacts_at": None,
                               "parts": memory.filling(body.get("messages") or [], tools, body.get("system"),
                                                       read, wrote)}
                count, (last_count, last_used) = len(body.get("messages") or []), run.prompt
                run.prompt = (count, read + wrote)
                if read and count < last_count and read < last_used * 0.8 and last_used > talk.window * 0.3:
                    run.warning, run.warned = "", {}
                    self._event(session_id, "compaction", {"role": "developer", "before": last_used, "after": read,
                                                           "window": talk.window, "notes": ""})
                elif run.warning and read + wrote < talk.window * NEARLY_FULL * 0.8:
                    run.warning, run.warned = "", {}
                elif read + wrote > talk.window * NEARLY_FULL and "failed" not in run.warned:
                    self._memory_warning(session_id, run, "full", f"The model's memory is nearly full ({self._fill(run)}). The "
                                         "run stops if it cannot be summarised.")
                turn["reply"] = reply
                turn["done"].set()
                run.show(f"working in {harnesses.name_of(key)}", role="developer")
            return reply

        relay = harnesses.Relay(model, answer)
        close.append(relay.close)
        waited = [0.0]
        rejected: set[str] = set()

        def allow_command(command: str, reason: str) -> bool:
            if command in rejected:
                return False  # the user has answered that already
            if run.command_mode == "ask":
                run.waited = 0.0
                allowed = self._approved(session_id, run, command, None, reason)
                waited[0] += run.waited
                if not allowed:
                    rejected.add(command)
                return allowed
            return run.command_mode == "auto"

        def said(text: str, thought: str) -> None:
            # The reply is in the stream before its run is recorded, so its figures may be a moment away.
            if (text or thought) and run.replies:
                run.replies[0]["done"].wait(5)
            done = 0
            while done < len(run.replies) and run.replies[done]["done"].is_set():
                done += 1
            turn = run.replies[done - 1]["reply"] if done else {}
            del run.replies[:done]
            if not (text or thought or turn):
                return
            self._event(session_id, "assistant", {
                "role": "developer", "harness": harnesses.name_of(key), "content": text, "reasoning": thought,
                "tool_calls": [], "finish_reason": turn.get("finish_reason"), "run_id": turn.get("run_id"),
                "model": turn.get("model") or model, "lane": turn.get("lane"),
                "reasoning_effort": options["reasoning_effort"], "usage": turn.get("usage"),
                "timing": turn.get("timing"), "context_window": talk.window})

        def used_tool(call: dict) -> None:
            detail, output = call["detail"], call["output"]
            if "command" in detail:
                detail["command_mode"] = run.command_mode
                last = next((line for line in reversed(output.splitlines()) if line.strip()), "")
                code = call["exit_code"]
                talk.commands = [*talk.commands[-7:], f"{detail['command'][:200]} -> "
                                 + (f"exit {code}" if code is not None else call["status"])
                                 + (f": {last[:200]}" if call["status"] != "completed" else "")]
            self._event(session_id, "tool", {
                "call_id": call["call_id"], "name": call["name"], "status": call["status"],
                "output": memory.clip(output, 20_000), "exit_code": call["exit_code"],
                "duration_ms": call["duration_ms"], "role": "developer", **detail})
            try:
                self._record_tool(meta, {"tool_type": call["name"], "status": call["status"],
                                         "exit_code": call["exit_code"], "duration_ms": call["duration_ms"],
                                         "detail": {"source": SOURCE, "harness": key, **detail}})
            except Exception:  # noqa: BLE001 - telemetry must not stop the work
                LOGGER.exception("Could not record a coding agent tool event")

        def planned(items: list[dict]) -> None:
            try:
                state["plan"] = memory.read_plan(items)
            except ValueError:
                return  # an empty list
            self._save_state(session_id, state)

        earlier = state["harness"] or {}
        known = earlier.get("id") == key and earlier.get("sent", 0) < len(talk.messages)
        followed = self._traffic(session_id, self._row(session_id)["title"], program=harnesses.name_of(key))
        network, started = followed.__enter__()
        close.append(lambda: followed.__exit__(None, None, None))
        host = harnesses.Host(
            workspace=talk.workspace, home=self._homes / session_id / key, model=model, window=talk.window,
            url=relay.url, key=relay.key, command_mode=options["command_mode"], cancel=run.cancel, halt=run.halt,
            allow_command=allow_command, said=said, used_tool=used_tool, planned=planned,
            note=lambda text: self._event(session_id, "note", {"text": text, "level": "info"}),
            waited=lambda: waited[0], network=network, started=started)
        talk.harness, resumed = harnesses.launch(key, host, earlier.get("session", "") if known else "")
        close.append(talk.harness.close)
        talk.sent = earlier["sent"] if resumed else 0

    @staticmethod
    def _fill(run: _Run) -> str:
        context = run.developer_context
        return f"{context['used']:,} of {context['window']:,} tokens used" if context else "size unknown"

    def _memory_warning(self, session_id: str, run: _Run, kind: str, text: str) -> None:
        """Shown on the page until memory is freed, and put in the transcript once for each attempt."""
        run.warning = text
        before, run.warned[kind] = run.warned.get(kind), time.monotonic()
        if before is None or run.warned[kind] - before > 60:
            self._event(session_id, "note", {"text": text, "level": "warn"})

    def _delegate(self, session_id: str, run: _Run, state: dict, talk: _Talk) -> _Outcome:
        """Give the harness what it has not been told yet, and wait until it is done."""
        harness = talk.harness
        news = "\n\n".join(m["content"] for m in talk.messages[talk.sent:] if m["role"] == "user")
        if not talk.sent:  # it knows nothing yet
            news = harness_prompt(talk.workspace.root, self._requests(session_id), state["files"], state["findings"],
                                  stages=talk.options.get("stages", False), finished=state["stages"],
                                  room=min(20_000, talk.window // 4))
        self._save_messages(session_id, talk)
        harness.used_tools = False
        run.show(f"working in {harness.name}", role="developer")
        text = harness.turn(news)
        if run.cancel.is_set():
            raise Cancelled()
        talk.messages.append({"role": "assistant", "content": text or "(No summary.)"})
        talk.sent = len(talk.messages)
        self._save_messages(session_id, talk)
        state["harness"] = {"id": harness.key, "session": harness.session, "sent": talk.sent}
        self._save_state(session_id, state)
        if run.halt.is_set():
            return _Outcome(text, False, "Stopped at the step limit. Send a follow-up to continue.", harness.used_tools)
        if harness.reason:
            return _Outcome(text, False, harness.reason, harness.used_tools)
        if not text and not harness.used_tools:
            raise AgentError(f"{harness.name} returned nothing. Try a lower thinking level (or Off) or another harness.")
        if text.upper().startswith("BLOCKED"):
            return _Outcome(text, False, f"The agent needs you: {text[8:].strip() or 'see its last message'}",
                            harness.used_tools)
        return _Outcome(text, used_tools=harness.used_tools)

    @staticmethod
    def _unfinished(state: dict, talk: _Talk, text: str, reply: dict) -> str | None:
        """What to tell a model that has stopped before its job is done, or None when it may stop."""
        if reply["finish_reason"] == "length":
            return "Your reply was cut off by the output limit. Continue from where it stopped, in smaller steps."
        if talk.role == "reviewer":
            review = text_review(text)
            if review and (review["verdict"] == "fail" or talk.opened):
                talk.review = review
                return None
            return ("Read the changed files first, then call submit_review." if not talk.opened
                    else "Finish by calling submit_review with your verdict.")
        left = [i["step"] for i in state["plan"] if i["status"] != "done"]
        if talk.options.get("stages") and stage_done(text) is not None:
            return None  # the rest of the list is for later stages
        if left and talk.worked and not text.upper().startswith("BLOCKED"):
            return ("The task list still has unfinished steps:\n" + "\n".join(f"- {step}" for step in left)
                    + "\nCarry on with them now. If some are already done, mark them with update_plan. If you cannot go on "
                    "without the user, reply starting with 'BLOCKED:'.")
        return None

    def _converse(self, session_id: str, run: _Run, state: dict, talk: _Talk, meta: dict) -> _Outcome:
        """Model turns and tool calls until the model is done."""
        if talk.harness:
            return self._delegate(session_id, run, state, talk)
        used_tools = False
        empty = repeated = nudges = 0
        last_failure = None
        self._save_messages(session_id, talk)

        def nudge(text: str) -> None:
            talk.messages.append({"role": "user", "content": text, memory.NUDGE_TAG: True})

        def stalled() -> _Outcome:
            return _Outcome("Stopped: the model kept repeating itself.", False,
                            "The model kept repeating itself without making progress. Send a follow-up to "
                            "continue, or try another model.", used_tools)

        for step in range(talk.steps):
            if run.cancel.is_set():
                raise Cancelled()
            if talk.role == "reviewer" and step == talk.steps - 3:
                nudge("You are almost out of steps. Call submit_review now with what you have verified.")
            if talk.window and talk.meter.tokens(talk.messages) > memory.prompt_limit(talk.window):
                self._compact(session_id, run, state, talk, meta)
                idle = talk.progress.idle_compactions
                if idle >= MAX_IDLE_COMPACTIONS and talk.role == "developer":
                    return stalled()
                if idle >= 2:
                    nudge("You have filled your context window several times without changing anything. "
                          + ("Call submit_review with what you have verified so far, unless something essential is unread."
                             if talk.role == "reviewer" else
                             "Work on one file at a time: read it (only the part you need), edit it, then go to the next."))
            reply = self._ask(session_id, run, state, talk, meta)
            calls = reply["tool_calls"]
            self._event(session_id, "assistant", {
                "role": talk.role, "content": reply["content"], "reasoning": reply["reasoning"],
                "tool_calls": [{"id": c["id"], "name": c["name"], "arguments": c["arguments"][:4000]} for c in calls],
                "finish_reason": reply["finish_reason"], "run_id": reply.get("run_id"), "model": reply.get("model"),
                "lane": reply.get("lane"), "reasoning_effort": talk.target["reasoning_effort"],
                "usage": reply.get("usage"), "timing": reply.get("timing"), "context_window": talk.window or None})
            only_thought = reply["finish_reason"] == "length" and not calls and not reply["content"].strip()
            if reply["finish_reason"] == REPETITION or only_thought:
                # left out of the conversation, where it would start the loop again
                talk.loops += 1
                talk.stuck += 1
                if talk.loops >= MAX_LOOPS:
                    return stalled()
                nudge("Your last reply was stopped because it "
                      + ("used all its space thinking." if only_thought else "repeated itself.")
                      + (" Do not think it over again. Whatever you could not settle counts against the work: report that "
                         "requirement as not met, with a must_fix issue saying what you doubt. Then go on with the review, "
                         "or call submit_review." if talk.role == "reviewer" else
                         " Do not think it over again. Decide with what you know and take the next step now."))
                continue
            talk.loops = 0
            assistant: dict[str, Any] = {"role": "assistant", "content": reply["content"]}
            if reply["reasoning"]:
                assistant["reasoning_content"] = reply["reasoning"]
            if calls:
                assistant["tool_calls"] = [{"id": c["id"], "type": "function", "function": {
                    "name": c["name"], "arguments": c["arguments"] if _is_object(c["arguments"]) else "{}"}} for c in calls]
            talk.messages.append(assistant)
            self._save_messages(session_id, talk)
            if not calls:
                text = reply["content"].strip()
                if not text:
                    empty += 1
                    if empty >= 2:
                        raise AgentError("The model returned an empty reply twice. Try a lower thinking level (or Off) or another model.")
                    nudge("Your reply was empty. Continue with a tool call, or give your final summary.")
                    continue
                more = self._unfinished(state, talk, text, reply)
                if more and nudges < MAX_NUDGES:
                    nudges += 1
                    nudge(more)
                    continue
                if talk.role == "developer" and text.upper().startswith("BLOCKED"):
                    return _Outcome(text, False, f"The agent needs you: {text[8:].strip() or 'see its last message'}",
                                    used_tools)
                return _Outcome(text, used_tools=used_tools)
            used_tools, empty, advice = True, 0, ""
            for index, call in enumerate(calls):
                made = run.changes
                talk.crowded = index > 0 and talk.window > 0 and (
                    talk.meter.tokens(talk.messages) > memory.prompt_limit(talk.window) * 0.7)
                ok, output = self._execute(session_id, run, state, talk, call, reply, meta)
                talk.messages.append({"role": "tool", "tool_call_id": call["id"], "content": output})
                self._save_messages(session_id, talk)
                signature = (call["name"], call["arguments"])
                repeated = repeated + 1 if not ok and signature == last_failure else 0
                last_failure = None if ok else signature
                if repeated >= 2:
                    raise AgentError(f"The model repeated the same failing {call['name']} call three times.")
                changed = run.changes > made
                talk.worked = talk.worked or changed
                if output != memory.NO_ROOM:  # asking for it again later is not going in circles
                    advice = talk.progress.note(call["name"], call["arguments"], ok, changed) or advice
            if talk.review:
                return _Outcome(talk.review["summary"], used_tools=True)
            if advice == "stop":
                return stalled()
            if advice:
                if advice == "reset":
                    self._compact(session_id, run, state, talk, meta, keep_tail=False)
                nudge("You are repeating calls you have already made, with nothing changed in between. Stop gathering "
                      "information. Decide the next concrete step towards finishing the task and take it now: "
                      + ("call submit_review." if talk.role == "reviewer" else
                         "write or edit a file, or run a check. If everything is done, give your final summary."))
        return _Outcome("Reached the step limit before finishing.", False,
                        "Stopped at the step limit. Send a follow-up to continue.", used_tools)

    def _execute(self, session_id: str, run: _Run, state: dict, talk: _Talk, call: dict, reply: dict,
                 meta: dict) -> tuple[bool, str]:
        name, started, workspace, options = call["name"], time.monotonic(), talk.workspace, talk.options
        run.show(f"running {name}", role=talk.role)
        run.waited = 0.0
        exit_code, status, detail = None, "completed", {}
        try:
            arguments = json.loads(call["arguments"] or "{}")
            if not isinstance(arguments, dict):
                raise ValueError("arguments must be a JSON object")
            detail = {k: str(arguments[k])[:500] for k in ("path", "command", "pattern") if arguments.get(k)}
            if name == "run_command" and run.command_mode == "off":
                raise WorkspaceError("Running commands is disabled for this session.")
            if name not in {t["function"]["name"] for t in talk.tools}:
                raise WorkspaceError(
                    f"There is no tool called {name!r}." + (" You are reviewing: report the problem instead of changing files."
                                                            if talk.role == "reviewer" else ""))
            if talk.progress.shown(name, call["arguments"]):
                status, output = "skipped", memory.ALREADY_SHOWN
            elif talk.crowded and name in memory.READ_TOOLS:
                status, output = "postponed", memory.NO_ROOM
            elif name == "update_plan":
                state["plan"] = memory.read_plan(arguments.get("items"))
                self._save_state(session_id, state)
                talk.worked = True
                left = sum(item["status"] != "done" for item in state["plan"])
                output = f"Saved. {left} of {len(state['plan'])} steps are left." if left else "Saved. Every step is done."
            elif name == "submit_review":
                review = read_review(arguments)
                if review["verdict"] == "pass" and not talk.opened:
                    raise WorkspaceError("You have not looked at any file yet. Read the changed files, then submit again.")
                talk.review, output = review, "Review received."
            elif name == "run_command":
                command_mode = run.command_mode
                detail["command_mode"] = command_mode
                status, exit_code, output = self._command(session_id, run, workspace, arguments,
                                                          ask=command_mode == "ask")
                last = next((line for line in reversed(output.splitlines()) if line.strip()), "")
                talk.commands = [*talk.commands[-7:], f"{detail.get('command', '')[:200]} -> "
                                 + (f"exit {exit_code}" if exit_code is not None else status)
                                 + (f": {last[:200]}" if status != "completed" else "")]
            elif name == "check_files":
                checks = self._checks(session_id, workspace)
                output = "\n".join(f"{c['path']}: {'OK' if c['ok'] else c['error']}" for c in checks) \
                    or "No changed files that can be parsed."
            else:
                actions = {
                    "list_files": (workspace.list_files, ("path",)),
                    "read_file": (workspace.read_file, ("path", "offset", "limit")),
                    "search_files": (workspace.search, ("pattern", "path", "glob")),
                    "make_directory": (workspace.make_directory, ("path",)),
                    "write_file": (workspace.write_file, ("path", "content")),
                    "edit_file": (workspace.edit_file, ("path", "old_string", "new_string", "replace_all")),
                    "delete_file": (workspace.delete_file, ("path",)),
                }
                if name not in actions:
                    raise WorkspaceError(f"There is no tool called {name!r}.")
                function, accepted = actions[name]
                output = function(**{k: arguments[k] for k in accepted if k in arguments and arguments[k] is not None})
        except json.JSONDecodeError as exc:
            status, output = "failed", (f"The tool arguments were not valid JSON ({exc}). If the reply was cut off, "
                                        "write a smaller file or split it.")
        except (WorkspaceError, OSError, TypeError, ValueError) as exc:
            status, output = "failed", f"Error: {exc}"
        duration = round((time.monotonic() - started - run.waited) * 1000, 1)  # waiting for the user is not the tool's time
        limit = workspace.read_limit
        output = memory.condense(output, limit // 2) if name == "run_command" else memory.clip(output, limit + 1000)
        if status == "completed" and name in ("read_file", "search_files", "run_command"):
            talk.opened += 1
        self._event(session_id, "tool", {"call_id": call["id"], "name": name, "status": status, "output": output,
                                          "exit_code": exit_code, "duration_ms": duration, "role": talk.role,
                                          "waited_ms": round(run.waited * 1000), **detail})
        try:
            self._record_tool(meta, {"tool_type": name or "unknown", "status": status, "exit_code": exit_code,
                                     "duration_ms": duration, "run_id": reply.get("run_id"),
                                     "detail": {"source": SOURCE, **detail}})
        except Exception:  # noqa: BLE001 - telemetry must not stop the work
            LOGGER.exception("Could not record a coding agent tool event")
        if run.cancel.is_set():
            raise Cancelled()
        return status in ("completed", "skipped", "postponed"), output

    def _approved(self, session_id: str, run: _Run, command: str, timeout: int | None, reason: str) -> bool:
        """Wait for the user to allow or reject a command."""
        with self._lock:
            if run.command_mode != "ask":  # changed a moment ago
                return run.command_mode == "auto"
            run.decided.clear()
            run.approval = {"id": uuid.uuid4().hex, "command": command, "timeout_seconds": timeout,
                            "reason": reason[:500]}
        self._set(session_id, status="waiting_approval")
        run.show("waiting for your approval")
        if run.cancel.is_set():
            run.decided.set()
        asked = time.monotonic()
        run.decided.wait()
        run.waited = time.monotonic() - asked
        run.approval = None
        if run.cancel.is_set():
            raise Cancelled()
        self._set(session_id, status="running")
        return run.decision

    def _command(self, session_id: str, run: _Run, workspace: Workspace, arguments: dict,
                 *, ask: bool) -> tuple[str, int | None, str]:
        command = arguments.get("command")
        if not isinstance(command, str) or not command.strip():
            raise WorkspaceError("command is required.")
        timeout = max(5, min(600, int(arguments.get("timeout_seconds") or 120)))
        if ask and not self._approved(session_id, run, command, timeout, str(arguments.get("reason") or "")):
            return "rejected", None, "The user rejected this command. Do not retry it; continue without it."
        if run.cancel.is_set():
            raise Cancelled()
        run.show("running a command")
        with self._traffic(session_id, self._row(session_id)["title"], command=command) as (network, started):
            code, output, stopped = run_command(command, workspace.root, timeout, run.cancel, network, started)
        if stopped == "timeout":
            return "timeout", code, f"Stopped after {timeout} s.\n{output}"
        return ("completed" if code == 0 else "failed"), code, f"Exit code {code}.\n{output}"


def _is_object(text: str) -> bool:
    try:
        return isinstance(json.loads(text), dict)
    except json.JSONDecodeError:
        return False
