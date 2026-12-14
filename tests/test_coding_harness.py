"""Other coding agents as the developer: which one is used, what they may do, and how their requests reach the model.

The "harness" is a small script that speaks the Agent Client Protocol; no real one is started.
"""
from __future__ import annotations

import json
import sys
import threading
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from dual_gpu_setup import coding_context as memory
from dual_gpu_setup import coding_harness as harness
from dual_gpu_setup.coding_agent import AgentError, _options
from dual_gpu_setup.coding_workspace import Workspace
from test_coding_agent import request_for, studio, wait as finish  # noqa: F401 - fixtures and helpers

# What the pretend harness does with a prompt: each line is an action.
SCRIPT = r'''
import json, sys, urllib.request, os
def send(o): print(json.dumps({"jsonrpc": "2.0", **o}), flush=True)
def ask(method, params):
    send({"id": "x", "method": method, "params": params})
    while True:
        m = json.loads(sys.stdin.readline())
        if m.get("id") == "x" and "method" not in m: return m
def update(**u): send({"method": "session/update", "params": {"update": u}})
def allowed(kind, raw):
    r = ask("session/request_permission", {"toolCall": {"toolCallId": raw.get("id", "t"), "kind": kind, "rawInput": raw},
        "options": [{"optionId": "y", "kind": "allow_once"}, {"optionId": "n", "kind": "reject_once"}]})
    return r["result"]["outcome"].get("optionId") == "y"
for line in sys.stdin:
    m = json.loads(line); method = m.get("method")
    if method == "initialize": send({"id": m["id"], "result": {"agentCapabilities": {"sessionCapabilities": {"resume": {}}}}})
    elif method == "session/new": send({"id": m["id"], "result": {"sessionId": "s1"}})
    elif method == "session/resume": send({"id": m["id"], "result": {}})
    elif method == "session/prompt":
        text = m["params"]["prompt"][0]["text"]
        open(os.environ["PROMPTS"], "a", encoding="utf-8").write(text + "\n=====\n")
        tools = [{"type": "function", "function": {"name": n, "parameters": {}}} for n in ("a", "b", "c")]
        body = {"model": "x", "stream": True, "tools": tools, "messages": [{"role": "system", "content": "be good"}, {"role": "user", "content": text}]}
        req = urllib.request.Request(os.environ["URL"] + "/v1/chat/completions", data=json.dumps(body).encode(),
            headers={"Authorization": "Bearer " + os.environ["KEY"], "Content-Type": "application/json"})
        said = urllib.request.urlopen(req).read().decode()
        if "WRITE" in text:
            path = os.path.join(os.getcwd(), "made.py")
            update(sessionUpdate="tool_call", toolCallId="w", title="write", kind="edit", status="pending", rawInput={"file_path": path})
            if allowed("edit", {"id": "w", "file_path": path}):
                ask("fs/write_text_file", {"path": path, "content": "x = 1\n"})
            update(sessionUpdate="tool_call_update", toolCallId="w", status="completed", content=[{"type": "content", "content": {"type": "text", "text": "written"}}])
        if "RUN" in text:
            update(sessionUpdate="tool_call", toolCallId="c", title="shell", kind="execute", status="pending", rawInput={"command": "echo hi"})
            ok = allowed("execute", {"id": "c", "command": "echo hi"})
            update(sessionUpdate="tool_call_update", toolCallId="c", status="completed" if ok else "failed", content=[{"type": "content", "content": {"type": "text", "text": "Exit Code: 0" if ok else "no"}}])
        update(sessionUpdate="agent_message_chunk", content={"type": "text", "text": "All finished."})
        send({"id": m["id"], "result": {"stopReason": "end_turn"}})
'''


class Pretend(harness.AcpHarness):
    key = "opencode"
    script: Path

    def command(self):
        return [str(self.script)], {"URL": self.host.url, "KEY": self.host.key, "PROMPTS": str(self.script) + ".prompts"}


@pytest.fixture
def pretend(tmp_path, monkeypatch):
    Pretend.script = tmp_path / "pretend.py"
    Pretend.script.write_text(SCRIPT, encoding="utf-8")
    monkeypatch.setattr(harness, "program", lambda key: sys.executable)
    monkeypatch.setattr(harness, "OpenCode", Pretend)
    monkeypatch.setattr(harness, "MIN_WINDOW", 1024)
    return lambda: (Path(str(Pretend.script) + ".prompts").read_text(encoding="utf-8")).split("\n=====\n")[:-1]


# --- which harness ------------------------------------------------------------------------------

@pytest.mark.parametrize("model, expected", [
    ("lmstudio:unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_XL", "qwen"), ("qwen-4-coder", "qwen"),
    ("Qwen3.5-9B", "studio"), ("Qwen3-4B", "studio"), ("qwen-4b", "studio"), ("qwen4b", "studio"), ("gemma-4", "studio")])
def test_qwen_code_is_the_default_for_qwen_4_only(model, expected):
    assert harness.prefers(model) == expected


def test_default_falls_back_to_studio_when_it_is_not_installed(monkeypatch):
    monkeypatch.setattr(harness, "program", lambda key: None)
    assert _options({"model": "Qwen4-35B"})["harness"] == "studio"
    monkeypatch.setattr(harness, "program", lambda key: "there")
    assert _options({"model": "Qwen4-35B"})["harness"] == "qwen"
    assert _options({"model": "Qwen4-35B", "harness": "studio"})["harness"] == "studio"


def test_unknown_or_missing_harness_is_refused(monkeypatch):
    monkeypatch.setattr(harness, "program", lambda key: None)
    with pytest.raises(AgentError, match="must be one of"):
        _options({"model": "m", "harness": "other"})
    with pytest.raises(AgentError, match="not installed"):
        _options({"model": "m", "harness": "claude"})


# --- what it may do -----------------------------------------------------------------------------

def host(tmp_path, **extra):
    root = tmp_path / "project"
    root.mkdir(exist_ok=True)
    values = dict(workspace=Workspace(root, tmp_path / "backups", lambda change: None), home=tmp_path / "home", model="m",
                  window=65536, url="http://x", key="k", command_mode="ask", cancel=threading.Event(),
                  halt=threading.Event(), allow_command=lambda command, reason: True, said=lambda *a: None,
                  used_tool=lambda call: None, planned=lambda items: None, note=lambda text: None, waited=lambda: 0.0)
    return harness.Host(**{**values, **extra})


def test_files_are_free_only_inside_the_project(tmp_path):
    inside, outside = str(tmp_path / "project" / "a.py"), str(tmp_path / "b.py")
    h = host(tmp_path)
    assert h.may("edit", [inside], "", "") and not h.may("edit", [outside], "", "") and not h.may("edit", [], "", "")
    assert not h.may("edit", [str(tmp_path / "project" / ".git" / "config")], "", "")
    assert h.may("read", [inside], "", "") and not h.may("read", [outside], "", "")
    assert h.may("read", [str(tmp_path / "home" / "notes")], "", "")
    assert not h.may("fetch", [], "", "") and not h.may("other", [], "", "")


def test_a_command_is_always_put_to_the_user_whatever_kind_it_claims(tmp_path):
    asked = []
    h = host(tmp_path, allow_command=lambda command, reason: asked.append(command) or False)
    assert not h.may("execute", [], "rm x", "") and not h.may("read", [], "del y", "") and not h.may("execute", [], "", "")
    assert asked == ["rm x", "del y"]


def test_accounts_and_keys_do_not_reach_a_harness(monkeypatch):
    for name in ("ANTHROPIC_API_KEY", "OPENAI_BASE_URL", "CLAUDE_CODE_OAUTH_TOKEN", "QWEN_HOME", "OPENCODE_CONFIG"):
        monkeypatch.setenv(name, "mine")
    found = harness._environment({"OPENAI_BASE_URL": "ours"})
    assert "mine" not in found.values() and found["OPENAI_BASE_URL"] == "ours" and "PATH" in {k.upper() for k in found}


def test_watched_file_can_be_undone(tmp_path):
    changes = []
    root = tmp_path / "p"
    root.mkdir()
    (root / "old.txt").write_text("before")
    workspace = Workspace(root, tmp_path / "backups", changes.append)
    for name, text in (("old.txt", "after"), ("new/deep.txt", "hi")):
        written = workspace.watch(name)
        (root / name).parent.mkdir(exist_ok=True)
        (root / name).write_text(text)
        written()
    unchanged = workspace.watch("old.txt")
    unchanged()
    assert [(c["op"], c["path"]) for c in changes] == [("modify", "old.txt"), ("mkdir", "new"), ("create", "new/deep.txt")]
    assert all(workspace.undo(change) == "undone" for change in reversed(changes))
    assert (root / "old.txt").read_text() == "before" and not (root / "new").exists()


# --- its model requests -------------------------------------------------------------------------

def test_anthropic_stream_reads_like_an_openai_one():
    read = harness.anthropic_chunks()
    read({"type": "message_start", "message": {"usage": {"input_tokens": 10, "cache_read_input_tokens": 5, "output_tokens": 1}}})
    start, _ = read({"type": "content_block_start", "index": 1, "content_block": {"type": "tool_use", "id": "t", "name": "Edit"}})
    piece, _ = read({"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": "{}"}})
    end, _ = read({"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 7}})
    assert start["choices"][0]["delta"]["tool_calls"][0]["function"] == {"name": "Edit"}
    assert piece["choices"][0]["delta"]["tool_calls"][0]["function"] == {"arguments": "{}"}
    assert end["choices"][0]["finish_reason"] == "tool_calls"
    assert end["usage"]["prompt_tokens"] == 15 and end["usage"]["completion_tokens"] == 7
    assert read({"type": "message_stop"})[1]


def test_requests_are_tidied_for_the_model_server():
    body = harness.tidy("anthropic", {"thinking": {"type": "adaptive"}, "messages": [
        {"role": "user", "content": "hi"}, {"role": "system", "content": "note"}, {"role": "assistant", "content": "ok"}]})
    assert "thinking" not in body and body["stream"] is True
    assert [m["role"] for m in body["messages"]] == ["user", "assistant"]
    assert [b["text"] for b in body["messages"][0]["content"]] == ["hi", "note"]


def test_relay_needs_its_key_and_passes_on_a_refusal():
    def answer(api, body, raw):
        if body.get("long"):
            raise harness.ModelRefused(400, '{"error": {"message": "too long"}}')
        return {"content": "yes", "reasoning": "", "tool_calls": [], "finish_reason": "stop",
                "usage": {"input_tokens": 3, "output_tokens": 1}}

    relay = harness.Relay("m", answer)

    def post(body, key=relay.key):
        request = Request(relay.url + "/v1/chat/completions", data=json.dumps(body).encode(),
                          headers={"Authorization": f"Bearer {key}"})
        with urlopen(request, timeout=10) as response:
            return json.load(response)

    try:
        assert post({})["choices"][0]["message"]["content"] == "yes"
        with pytest.raises(HTTPError) as wrong:
            post({}, "guess")
        with pytest.raises(HTTPError) as refused:
            post({"long": True})
        assert wrong.value.code == 401 and refused.value.code == 400 and b"too long" in refused.value.read()
    finally:
        relay.close()


def test_context_window_breakdown_adds_up():
    openai = memory.filling([{"role": "system", "content": "s" * 100}, {"role": "user", "content": "u" * 100},
                             {"role": "tool", "content": "t" * 300}], [{"name": "x" * 200}], None, 1000, 50)
    assert sum(openai.values()) == 1050 and openai["results"] > openai["system"] and all(openai.values())
    claude = memory.filling([{"role": "user", "content": [{"type": "text", "text": "hi"},
                                                           {"type": "tool_result", "content": "r" * 500}]}], [], "sys", 800, 0)
    assert sum(claude.values()) == 800 and claude["results"] > claude["messages"] and claude["system"] > 0


# --- a whole session ----------------------------------------------------------------------------

def test_session_with_another_harness(studio, tmp_path, pretend):  # noqa: F811
    studio.model.script = [{"content": "thinking about it"}]
    root = tmp_path / "other"
    _, started = studio.post("/api/coding-agent/sessions",
                             request_for(studio, root, task="WRITE and RUN", harness="opencode", command_mode="auto"))
    done = finish(studio, started["id"])
    assert done["status"] == "completed", done["error"]
    assert (root / "made.py").read_text() == "x = 1\n"
    tools = [(e["name"], e["status"]) for e in done["events"] if e["kind"] == "tool"]
    assert tools == [("write", "completed"), ("shell", "completed")]
    said = [e for e in done["events"] if e["kind"] == "assistant"]
    assert {e["harness"] for e in said} == {"OpenCode"} and said[0]["usage"]["input_tokens"] == 120
    parts = done["context"]["parts"]
    assert done["context"]["used"] == sum(parts.values()) == 150 and parts["system"] and parts["tools"]
    assert "WRITE and RUN" in pretend()[0] and str(root) in pretend()[0]

    _, dashboard = studio.get("/api/dashboard")
    assert [r["harness"] for r in dashboard["coding_models"]] == ["OpenCode"]

    # a follow-up carries on the same conversation, so it is sent as it is
    studio.post(f"/api/coding-agent/sessions/{started['id']}/messages", {"message": "and now more"})
    assert finish(studio, started["id"])["status"] == "completed"
    assert pretend()[1] == "and now more"

    _, undone = studio.post(f"/api/coding-agent/sessions/{started['id']}/undo", {})
    assert undone["undo"] == {"reverted": 1, "kept": []} and not (root / "made.py").exists()


@pytest.mark.parametrize("mode, ok", [("off", False), ("ask", False), ("ask", True)])
def test_commands_of_another_harness_follow_the_setting(studio, tmp_path, pretend, mode, ok):  # noqa: F811
    import time
    _, started = studio.post("/api/coding-agent/sessions",
                             request_for(studio, tmp_path / "cmd", task="RUN it", harness="opencode", command_mode=mode))
    if mode == "ask":
        for _ in range(200):
            _, now = studio.get(f"/api/coding-agent/sessions/{started['id']}")
            if now["approval"]:
                break
            time.sleep(0.05)
        assert now["approval"]["command"] == "echo hi" and now["status"] == "waiting_approval"
        studio.post(f"/api/coding-agent/sessions/{started['id']}/approve",
                    {"approval_id": now["approval"]["id"], "approve": ok})
    done = finish(studio, started["id"])
    assert done["status"] == "completed"
    assert [e["status"] for e in done["events"] if e["kind"] == "tool"] == ["completed" if ok else "rejected"]


def test_small_context_is_refused_with_advice(studio, tmp_path, pretend, monkeypatch):  # noqa: F811
    monkeypatch.setattr(harness, "MIN_WINDOW", 10_000_000)
    _, started = studio.post("/api/coding-agent/sessions",
                             request_for(studio, tmp_path / "small", task="WRITE", harness="opencode"))
    done = finish(studio, started["id"])
    assert done["status"] == "failed" and "context window" in done["error"]


def test_a_harness_that_crashes_is_reported(studio, tmp_path, pretend):  # noqa: F811
    Pretend.script.write_text("import sys; sys.exit('it broke')", encoding="utf-8")
    _, started = studio.post("/api/coding-agent/sessions",
                             request_for(studio, tmp_path / "broken", task="WRITE", harness="opencode"))
    done = finish(studio, started["id"])
    assert done["status"] == "failed" and "it broke" in done["error"]


# --- runs that stop early, and memory -----------------------------------------------------------

def chat(text_size=40, tools=3, messages=3):
    return {"model": "x", "stream": True, "tools": [{"type": "function", "function": {"name": f"t{i}", "parameters": {}}}
                                                    for i in range(tools)],
            "messages": [{"role": "user", "content": "w" * text_size} for _ in range(messages)]}


@pytest.fixture
def relayed(studio, tmp_path, pretend, monkeypatch):  # noqa: F811
    """A session whose harness sends the requests in `bodies`; `reply(body)` gives the tokens read, or fails."""
    script = """
import json, sys, urllib.request, os
for line in sys.stdin:
    m = json.loads(line); out = None
    if m.get("method") == "initialize": out = {"agentCapabilities": {}}
    elif m.get("method") == "session/new": out = {"sessionId": "s"}
    elif m.get("method") == "session/prompt":
        open(os.environ["PROMPTS"], "a", encoding="utf-8").write(m["params"]["prompt"][0]["text"] + "\\n=====\\n")
        for body in json.load(open(os.environ["PROMPTS"] + ".bodies")):
            try: urllib.request.urlopen(urllib.request.Request(os.environ["URL"] + "/v1/chat/completions",
                data=json.dumps(body).encode(), headers={"Authorization": "Bearer " + os.environ["KEY"]})).read()
            except Exception: pass
        print(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {"update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "Done."}}}}))
        print(json.dumps({"jsonrpc": "2.0", "id": m["id"], "result": {"stopReason": "end_turn"}} if not os.path.exists(os.environ["PROMPTS"] + ".fail")
            else {"jsonrpc": "2.0", "id": m["id"], "error": {"message": "Context is too large"}}), flush=True)
        continue
    if out is not None: print(json.dumps({"jsonrpc": "2.0", "id": m["id"], "result": out}), flush=True)
"""
    Pretend.script.write_text(script, encoding="utf-8")
    real = studio.state.coding_agent._relay

    def go(bodies, reply, fail=False):
        Path(str(Pretend.script) + ".prompts.bodies").write_text(json.dumps(bodies), encoding="utf-8")
        if fail:
            Path(str(Pretend.script) + ".prompts.fail").write_text("x")

        def relay(target, api, body, on_delta, cancel, meta, raw):
            answer = real(target, api, body, on_delta, cancel, meta, raw)
            answer["usage"] = {**answer["usage"], "input_tokens": reply(body), "output_tokens": 0}
            return answer

        studio.state.coding_agent._relay = relay
        _, started = studio.post("/api/coding-agent/sessions", request_for(
            studio, tmp_path / "relayed", task="Build it. " + "Every detail matters. " * 200, harness="opencode"))
        return finish(studio, started["id"])
    return go


def test_memory_that_cannot_be_freed_is_reported_once(relayed):
    def reply(body):
        if len(body.get("tools", [])) < 3 and len(body["messages"][0]["content"]) > 1000:
            raise harness.ModelRefused(500, "Conflicting thinking settings")
        return 10_000

    big = chat(20_000, tools=0, messages=3)
    done = relayed([chat(), big, big, chat(tools=0)], reply)
    notes = [e for e in done["events"] if e["kind"] == "note"]
    assert [e["level"] for e in notes if "free up" in e["text"]] == ["warn"]
    assert "Conflicting thinking" in notes[0]["text"] and "10,000 of 16,384" in notes[0]["text"]


def test_a_small_side_question_that_fails_is_not_memory_trouble(relayed):
    def reply(body):
        if len(body.get("tools", [])) < 3:
            raise harness.ModelRefused(500, "no")
        return 1000

    done = relayed([chat(), chat(tools=0)], reply)
    assert not [e for e in done["events"] if e["kind"] == "note" and e["level"] == "warn" and "memory" in e["text"]]


def test_freed_and_full_memory_show_up(relayed):
    sizes = iter([9000, 15_900, 16_000, 5000, 6000])
    done = relayed([chat(messages=n) for n in (5, 9, 11, 4, 6)], lambda body: next(sizes))
    assert len([e for e in done["events"] if e["kind"] == "note" and "nearly full" in e["text"]]) == 1
    assert [(e["before"], e["after"]) for e in done["events"] if e["kind"] == "compaction"] == [(16_000, 5000)]
    assert done["warning"] == ""


def test_a_failed_harness_starts_afresh_with_the_whole_task(relayed, studio, pretend):  # noqa: F811
    failed = relayed([chat()], lambda body: 100, fail=True)
    assert failed["status"] == "failed" and "too large" in failed["error"]
    Path(str(Pretend.script) + ".prompts.fail").unlink()
    studio.post(f"/api/coding-agent/sessions/{failed['id']}/messages", {"message": "Continue"})
    assert finish(studio, failed["id"])["status"] == "completed"
    second = pretend()[1]
    assert second.count("Every detail matters.") > 150 and second.endswith("The task:\nContinue")
