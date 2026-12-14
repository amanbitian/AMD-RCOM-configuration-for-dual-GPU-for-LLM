"""The coding agent end to end against a scripted local model: files, safety, approvals, telemetry.

The "model" is a tiny HTTP server on an ephemeral port that speaks llama-server's streaming format, so the whole path
(HTTP API -> agent loop -> streamed tool calls -> disk -> run store) is the real one. No GPU or real server is used.
"""
from __future__ import annotations

import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

import app
from dual_gpu_setup import datasafe
from dual_gpu_setup import coding_context as memory
from dual_gpu_setup.coding_agent import CodingAgent, read_review, repair_history, stage_done
from dual_gpu_setup.coding_workspace import Workspace, WorkspaceError, open_project_folder

TEMPLATE = ("{% set reasoning_effort = reasoning_effort | default('medium') %}"
            "{% if reasoning_effort not in ['low', 'medium', 'high'] %}x{% endif %}{% if enable_thinking %}t{% endif %}")


def call(name, **arguments):
    return (name, arguments)


class FakeModel:
    """Replies are taken from `script` in order; each is a dict or a callable(request) -> dict."""

    def __init__(self):
        self.script: list = []
        self.requests: list[dict] = []
        self.stall = threading.Event()
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def do_GET(self):  # noqa: N802
                self.send_error(404)

            def do_POST(self):  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if not self.path.endswith("/v1/chat/completions"):
                    self.send_error(404)
                    return
                owner.requests.append(body)
                last = body["messages"][-1]
                if last["role"] == "user" and last["content"].endswith(memory.NOTES_REQUEST):
                    owner.script.insert(0, {"content": "My notes."})  # asked for when memory is compacted
                reply = owner.script.pop(0) if owner.script else {"content": "Done."}
                if callable(reply):
                    reply = reply(body)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()

                def send(value):
                    self.wfile.write(f"data: {json.dumps(value)}\n\n".encode())
                    self.wfile.flush()

                def delta(content, finish=None):
                    send({"choices": [{"delta": content, "finish_reason": finish}]})

                if reply.get("stall"):
                    owner.stall.wait(20)
                    return
                thought = reply.get("reasoning", "")
                for start in range(0, len(thought), 500):
                    delta({"reasoning_content": thought[start:start + 500]})
                if reply.get("content"):
                    delta({"content": reply["content"]})
                for index, (name, arguments) in enumerate(reply.get("tools", [])):
                    text = arguments if isinstance(arguments, str) else json.dumps(arguments)
                    delta({"tool_calls": [{"index": index, "id": f"c{len(owner.requests)}_{index}", "type": "function",
                                           "function": {"name": name, "arguments": text[:7]}}]})
                    delta({"tool_calls": [{"index": index, "function": {"arguments": text[7:]}}]})
                delta({}, reply.get("finish") or ("tool_calls" if reply.get("tools") else "stop"))
                send({"choices": [], "usage": {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150},
                      "timings": {"prompt_n": 120, "prompt_ms": 100, "prompt_per_second": 1200,
                                  "predicted_n": 30, "predicted_ms": 500, "predicted_per_second": 60}})
                self.wfile.write(b"data: [DONE]\n\n")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.stall.set()
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def studio(live_app, gguf_writer):
    model = FakeModel()
    live = live_app()
    live.state.config.policy.auto_load_models = False  # a test must never start a real llama-server
    weights = gguf_writer("builder.gguf", {"general.architecture": "qwen3", "tokenizer.chat_template": TEMPLATE})
    config = app.ModelConfig("builder", str(weights), reasoning_budget=-1, reasoning_mode="auto")
    lane = live.state.config.lanes[0]
    process = SimpleNamespace(ctx_size=16384, base_url=model.url, stop=lambda: None, device="TEST0", backend="rocm",
                              model_path=weights, proc=SimpleNamespace(poll=lambda: None, pid=0), pid=0,
                              tensor_split=None, build_command=lambda: [])
    live.state.manager.models_by_id["builder"] = config
    live.state.manager.handles[lane.key] = app.ServerHandle(lane.key, config, [lane], process)
    live.model, live.lane = model, lane.key
    yield live
    model.close()


def request_for(live, folder: Path, **extra):
    return {"workspace": str(folder), "create_folder": True, "task": "Build a greeter package", "model": "builder",
            "lane": live.lane, "verify": False, **extra}


def wait(live, session_id, statuses=("completed", "incomplete", "failed", "cancelled")):
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        status, session = live.get(f"/api/coding-agent/sessions/{session_id}")
        assert status == 200, session
        if session["status"] in statuses and (session["status"] == "waiting_approval" or not session["active"]):
            return session
        time.sleep(0.03)
    pytest.fail(f"session stuck in {session['status']}: {session['events'][-3:]}")


def run(live, folder, script, **extra):
    live.model.script = script
    status, started = live.post("/api/coding-agent/sessions", request_for(live, folder, **extra))
    assert status == 202, started
    return wait(live, started["id"])


def tool_events(session):
    return [e for e in session["events"] if e["kind"] == "tool"]


def test_builds_a_project_verifies_it_and_records_telemetry(studio, tmp_path):
    folder = tmp_path / "apps" / "greeter"
    session = run(studio, folder, [
        {"reasoning": "Plan the package.", "tools": [call("make_directory", path="greeter")]},
        {"tools": [call("write_file", path="greeter/core.py", content="def hello(name):\n    return f'Hi {name}'\n"),
                   call("write_file", path="README.md", content="# Greeter\n")]},
        {"content": "Created the greeter package."},
        # verification pass, in a fresh conversation
        {"tools": [call("read_file", path="greeter/core.py"), call("check_files")]},
        {"content": "hello(): PASS\nVERDICT: PASS"},
    ], verify=True, reasoning_effort="high")

    assert session["status"] == "completed", session
    assert (folder / "greeter" / "core.py").read_text().startswith("def hello")
    assert (folder / "README.md").read_text() == "# Greeter\n"
    assert session["result"]["verdict"] == "pass"
    assert session["result"]["checks"] == [{"path": "greeter/core.py", "ok": True, "error": None}]
    assert [e["status"] for e in tool_events(session)] == ["completed"] * 5
    # the chosen thinking level and the tools reach the model; the reviewer starts from a clean conversation
    first, review = studio.model.requests[0], studio.model.requests[3]
    assert first["reasoning_effort"] == "high"
    assert "run_command" in {t["function"]["name"] for t in first["tools"]}
    assert [m["role"] for m in review["messages"]] == ["system", "user"]
    assert "Build a greeter package" in review["messages"][1]["content"]

    status, history = studio.get("/api/runs?source=coding_agent")
    assert status == 200 and history["total"] == 5
    stored = studio.state.store.get(history["runs"][0]["id"])
    assert stored["source"] == "coding_agent" and stored["workload_kind"] == "coding_agent"
    assert stored["usage"]["input_tokens"] == 120 and stored["timing"]["tokens_per_second"] == 60
    assert stored["configuration"]["coding_session_id"] == session["id"]
    assert "Build a greeter" not in json.dumps(stored["request"])  # prompts stay out of the metrics database
    assert {r["agent_role"] for r in history["runs"]} == {"developer", "reviewer"}
    dashboard = studio.state.store.dashboard()
    assert dashboard["tool_summary"] == {"events": 5, "failed": 0, "success_rate": 100.0}
    assert dashboard["summary"]["total_runs"] == 5
    assert studio.state.store.get_project("greeter")["repo_path"] == str(folder.resolve())


@pytest.mark.parametrize("model_default", ["default", "high"])
@pytest.mark.parametrize("level", ["default", "high"])
def test_thinking_turned_off_by_a_harness_gets_no_effort(studio, level, model_default):
    handle = studio.state.manager.handles[studio.lane]
    handle.model.reasoning_effort = model_default

    def sent(**body):
        return studio.state._coding_agent_reasoning(handle, level, {"messages": [], **body})

    payload, details = sent(chat_template_kwargs={"enable_thinking": False}, reasoning_effort="low")
    assert payload["chat_template_kwargs"] == {"enable_thinking": False} and "reasoning_effort" not in payload
    assert details["effective_effort"] == "none"
    for kwargs in ({}, {"chat_template_kwargs": {"enable_thinking": True}}, {"chat_template_kwargs": None}):
        payload, _ = sent(**kwargs)
        wanted = level if level != "default" else model_default
        assert payload.get("reasoning_effort") == (None if wanted == "default" else wanted)


def test_follow_up_continues_the_conversation_and_thinking_can_be_switched_off(studio, tmp_path):
    session = run(studio, tmp_path / "proj", [{"tools": [call("write_file", path="a.txt", content="one\n")]},
                                             {"content": "Wrote a.txt."}])
    studio.model.script = [{"tools": [call("read_file", path="a.txt")]},
                           {"tools": [call("write_file", path="a.txt", content="two\n")]}, {"content": "Updated."}]
    status, _ = studio.post(f"/api/coding-agent/sessions/{session['id']}/messages",
                            {"message": "Change it to two", "reasoning_effort": "off"})
    assert status == 202
    after = wait(studio, session["id"])
    assert after["status"] == "completed", after
    assert (tmp_path / "proj" / "a.txt").read_text() == "two\n"
    follow = studio.model.requests[2]
    assert follow["chat_template_kwargs"] == {"enable_thinking": False} and "reasoning_effort" not in follow
    texts = [m.get("content") for m in follow["messages"]]
    assert "Build a greeter package" in texts and "Wrote a.txt." in texts and texts[-1] == "Change it to two"


def test_existing_files_are_never_lost(studio, tmp_path):
    folder = tmp_path / "existing"
    folder.mkdir()
    original = b"alpha\r\nbeta\r\n"
    (folder / "keep.txt").write_bytes(original)
    (folder / "old.py").write_bytes(b"x = 1\n")
    (folder / "mine.txt").write_bytes(b"v1\n")
    session = run(studio, folder, [
        {"tools": [call("write_file", path="keep.txt", content="gone")]},  # not read yet: refused
        {"tools": [call("read_file", path="keep.txt"), call("write_file", path="keep.txt", content="alpha\nGAMMA\n")]},
        {"tools": [call("delete_file", path="old.py"), call("write_file", path="new/file.py", content="y = 2\n"),
                   call("edit_file", path="mine.txt", old_string="v1", new_string="v2")]},
        {"content": "Done."},
    ])
    assert tool_events(session)[0]["status"] == "failed" and "read" in tool_events(session)[0]["output"]
    assert (folder / "keep.txt").read_bytes() == b"alpha\r\nGAMMA\r\n"  # Windows line endings kept
    assert not (folder / "old.py").exists()

    (folder / "mine.txt").write_bytes(b"the user's own later edit\n")
    status, undone = studio.post(f"/api/coding-agent/sessions/{session['id']}/undo")
    assert status == 200, undone
    assert (folder / "keep.txt").read_bytes() == original
    assert (folder / "old.py").read_bytes() == b"x = 1\n"
    assert not (folder / "new").exists()
    assert (folder / "mine.txt").read_bytes() == b"the user's own later edit\n"
    assert [k["path"] for k in undone["undo"]["kept"]] == ["mine.txt"]
    backups = list((studio.state.data_dir / "coding_agent_backups" / session["id"]).iterdir())
    assert original in {b.read_bytes() for b in backups}


def test_the_agent_cannot_leave_its_folder(studio, tmp_path):
    folder = tmp_path / "boxed"
    outside = tmp_path / "secret.txt"
    outside.write_text("private")
    session = run(studio, folder, [
        {"tools": [call("read_file", path="../secret.txt"), call("write_file", path=str(outside), content="x"),
                   call("write_file", path="sub/../../escape.txt", content="x"),
                   call("write_file", path=".git/config", content="x"), call("delete_file", path=".")]},
        {"content": "Stopped."},
    ])
    assert [e["status"] for e in tool_events(session)] == ["failed"] * 5
    assert outside.read_text() == "private" and not (tmp_path / "escape.txt").exists()
    assert not (folder / ".git").exists()


def test_unsafe_project_folders_are_refused(studio, tmp_path):
    root = Path(app.__file__).resolve().parent
    anchors = [Path.home(), Path(Path.home().anchor), root, root / "dual_gpu_setup", studio.state.data_dir / "x"]
    for folder in anchors:
        status, reply = studio.post("/api/coding-agent/sessions", request_for(studio, folder))
        assert status == 400, (folder, reply)
    assert studio.post("/api/coding-agent/sessions", request_for(studio, Path("relative")))[0] == 400
    status, reply = studio.post("/api/coding-agent/sessions",
                                {**request_for(studio, tmp_path / "nope"), "create_folder": False})
    assert status == 400 and not (tmp_path / "nope").exists()
    status, reply = studio.post("/api/coding-agent/sessions",
                                request_for(studio, tmp_path / "later", reasoning_effort="extreme"))
    assert status == 400 and "no thinking level" in reply["error"] and not (tmp_path / "later").exists()
    with pytest.raises(WorkspaceError):
        open_project_folder(str(tmp_path), False, protected=(tmp_path / "inside",))


def test_commands_wait_for_approval(studio, tmp_path):
    folder = tmp_path / "cmd"
    touch = f'"{sys.executable}" -c "open(\'ran.txt\',\'w\').write(\'yes\'); print(\'hello from the command\')"'
    studio.model.script = [{"tools": [call("run_command", command=touch)]},
                           {"tools": [call("run_command", command=touch)]}, {"content": "Done."}]
    _, started = studio.post("/api/coding-agent/sessions", request_for(studio, folder))
    sid = started["id"]
    waiting = wait(studio, sid, ("waiting_approval",))
    assert waiting["approval"]["command"] == touch and not (folder / "ran.txt").exists()
    assert studio.post(f"/api/coding-agent/sessions/{sid}/approve", {"approval_id": "wrong", "approve": True})[0] == 409
    studio.post(f"/api/coding-agent/sessions/{sid}/approve",
                {"approval_id": waiting["approval"]["id"], "approve": False})

    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        again = studio.get(f"/api/coding-agent/sessions/{sid}")[1]
        if again["approval"] and again["approval"]["id"] != waiting["approval"]["id"]:
            break
        time.sleep(0.03)
    assert not (folder / "ran.txt").exists()
    studio.post(f"/api/coding-agent/sessions/{sid}/approve", {"approval_id": again["approval"]["id"], "approve": True})
    done = wait(studio, sid)
    assert (folder / "ran.txt").read_text() == "yes"
    rejected, ran = tool_events(done)
    assert rejected["status"] == "rejected" and ran["status"] == "completed" and ran["exit_code"] == 0
    assert "hello from the command" in ran["output"]


def test_auto_approval_runs_commands_during_build_and_review(studio, tmp_path):
    status, overview = studio.get("/api/coding-agent")
    assert status == 200 and overview["command_modes"] == ["ask", "auto", "off"]
    folder = tmp_path / "auto"
    done = run(studio, folder, [
        {"tools": [call("write_file", path="README.md", content="# Demo\n"),
                   call("run_command", command="echo built>built.txt")]},
        {"content": "Build complete."},
        {"tools": [call("run_command", command="echo reviewed>reviewed.txt")]},
        {"content": "VERDICT: PASS"},
    ], command_mode="auto", verify=True)

    assert done["status"] == "completed" and done["approval"] is None
    assert done["result"]["verdict"] == "pass"
    assert (folder / "built.txt").read_text().strip() == "built"
    assert (folder / "reviewed.txt").read_text().strip() == "reviewed"
    commands = [event for event in tool_events(done) if event["name"] == "run_command"]
    assert [(event["command_mode"], event["exit_code"]) for event in commands] == [("auto", 0), ("auto", 0)]
    for request in (studio.model.requests[0], studio.model.requests[2]):
        assert "automatic approval" in request["messages"][0]["content"]
        assert "run_command" in {tool["function"]["name"] for tool in request["tools"]}

    sid = done["id"]
    studio.model.script = [{"tools": [call("run_command", command="echo follow-up>follow-up.txt")]},
                           {"content": "Done."}]
    status, _ = studio.post(f"/api/coding-agent/sessions/{sid}/messages", {"message": "Follow up", "command_mode": "ask"})
    assert status == 202
    waiting = wait(studio, sid, ("waiting_approval",))
    assert not (folder / "follow-up.txt").exists()
    status, _ = studio.post(f"/api/coding-agent/sessions/{sid}/approve",
                            {"approval_id": waiting["approval"]["id"], "approve": False})
    assert status == 200
    assert tool_events(wait(studio, sid))[-1]["status"] == "rejected"


def test_the_command_setting_can_change_while_a_session_works(studio, tmp_path):
    folder = tmp_path / "switch"
    studio.model.script = [{"tools": [call("run_command", command="echo one>one.txt")]},
                           {"tools": [call("run_command", command="echo two>two.txt")]}, {"content": "Done."}]
    _, started = studio.post("/api/coding-agent/sessions", request_for(studio, folder, command_mode="ask"))
    path = f"/api/coding-agent/sessions/{started['id']}"
    assert wait(studio, started["id"], ("waiting_approval",))["command_mode"] == "ask"
    assert studio.post(f"{path}/commands", {"command_mode": "sometimes"})[0] == 400
    assert studio.post(f"{path}/commands", {"command_mode": "ask"})[1]["approval"]  # still waiting
    status, now = studio.post(f"{path}/commands", {"command_mode": "auto"})
    assert status == 200 and now["command_mode"] == "auto" and not now["approval"]
    done = wait(studio, started["id"])  # the second command never asks
    assert done["status"] == "completed" and (folder / "one.txt").exists() and (folder / "two.txt").exists()
    assert done["request"]["command_mode"] == "auto"  # and it stays that way for a follow-up

    studio.post(f"{path}/commands", {"command_mode": "ask"})
    studio.model.script = [{"tools": [call("run_command", command="echo three>three.txt")]}, {"content": "Done."}]
    studio.post(f"{path}/messages", {"message": "Again"})
    wait(studio, started["id"], ("waiting_approval",))
    studio.post(f"{path}/commands", {"command_mode": "off"})
    assert tool_events(wait(studio, started["id"]))[-1]["status"] == "rejected" and not (folder / "three.txt").exists()


def test_commands_can_be_switched_off(studio, tmp_path):
    session = run(studio, tmp_path / "quiet", [{"tools": [call("run_command", command="echo no")]}, {"content": "ok"}],
                  command_mode="off")
    assert "run_command" not in {t["function"]["name"] for t in studio.model.requests[0]["tools"]}
    assert tool_events(session)[0]["status"] == "failed"


def test_cancel_stops_a_model_that_is_still_generating(studio, tmp_path):
    studio.model.script = [{"stall": True}]
    _, started = studio.post("/api/coding-agent/sessions", request_for(studio, tmp_path / "slow"))
    deadline = time.monotonic() + 5
    while not studio.model.requests and time.monotonic() < deadline:
        time.sleep(0.02)
    began = time.monotonic()
    assert studio.post(f"/api/coding-agent/sessions/{started['id']}/cancel")[0] == 200
    session = wait(studio, started["id"])
    assert session["status"] == "cancelled" and time.monotonic() - began < 5
    runs = studio.get("/api/runs?source=coding_agent")[1]["runs"]
    assert [r["status"] for r in runs] == ["cancelled"]


def test_two_sessions_cannot_share_a_folder(studio, tmp_path):
    studio.model.script = [{"stall": True}]
    _, first = studio.post("/api/coding-agent/sessions", request_for(studio, tmp_path / "shared"))
    status, reply = studio.post("/api/coding-agent/sessions", request_for(studio, tmp_path / "shared" / "sub"))
    assert status == 409, reply
    assert studio.post(f"/api/coding-agent/sessions/{first['id']}/undo")[0] == 409
    studio.post(f"/api/coding-agent/sessions/{first['id']}/cancel")
    wait(studio, first["id"])


def test_syntax_errors_leave_the_session_incomplete(studio, tmp_path):
    session = run(studio, tmp_path / "broken", [{"tools": [call("write_file", path="bad.py", content="def (:\n")]},
                                                {"content": "All good!"}])
    assert "SYNTAX ERROR" in tool_events(session)[0]["output"]
    assert session["status"] == "incomplete" and "bad.py" in session["error"]


def test_step_limit_and_repeated_failures_stop_the_loop(studio, tmp_path):
    again = {"tools": [call("read_file", path="missing.txt")]}
    session = run(studio, tmp_path / "loop", [again] * 5)
    assert session["status"] == "failed" and "three times" in session["error"]
    session = run(studio, tmp_path / "steps", [{"tools": [call("list_files")]}] * 5, max_steps=2)
    assert session["status"] == "incomplete" and "step limit" in session["error"]


def test_only_this_computers_dashboard_may_call_it(studio, tmp_path):
    body = json.dumps(request_for(studio, tmp_path / "remote")).encode()
    cases = [({"Host": "evil.example", "Content-Type": "application/json"}, 403),
             ({"Origin": "http://evil.example", "Content-Type": "application/json"}, 403),
             ({"Origin": "null", "Content-Type": "application/json"}, 403),
             ({"Origin": "http://127.0.0.1:3000", "Content-Type": "application/json"}, 403),  # another local page
             ({"Content-Type": "text/plain"}, 415)]
    for headers, expected in cases:
        with pytest.raises(HTTPError) as error:
            urlopen(Request(studio.base + "/api/coding-agent/sessions", data=body, headers=headers), timeout=5)
        assert error.value.code == expected, headers
    assert not (tmp_path / "remote").exists()
    own = Request(studio.base + "/api/coding-agent", headers={"Origin": studio.base})
    with urlopen(own, timeout=5) as response:
        assert response.status == 200


def test_disabled_by_configuration(live_app):
    live = live_app(project_toml="coding_agent_enabled = false")
    assert live.get("/api/coding-agent")[1]["enabled"] is False
    assert live.post("/api/coding-agent/sessions", {"task": "x"})[0] == 503
    assert not (live.state.data_dir / "coding_agent.sqlite3").exists()


def test_overview_lists_models_with_thinking_levels(studio):
    status, overview = studio.get("/api/coding-agent")
    assert status == 200 and overview["enabled"]
    lane = next(l for l in overview["lanes"] if l["key"] == studio.lane)
    assert lane["model"] == "builder" and lane["context_window"] == 16384


def test_restart_keeps_history_and_marks_unfinished_sessions(studio, tmp_path):
    session = run(studio, tmp_path / "kept", [{"content": "Nothing to do."}])
    agent = studio.state.coding_agent
    with agent._db() as db:
        db.execute("UPDATE coding_sessions SET status = 'running'")
    reopened = CodingAgent(studio.state.data_dir, validate=None, prepare=None, complete=None, record_tool=None)
    restored = reopened.get(session["id"])
    assert restored["status"] == "interrupted" and restored["events"]


def test_a_stopped_session_can_be_continued():
    history = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"},
               {"role": "assistant", "content": "", "tool_calls": [{"id": "0", "type": "function", "function": {
                   "name": "read_file", "arguments": "{}"}}]}]
    assert repair_history(history)[-1] == {"role": "tool", "tool_call_id": "0",
                                           "content": "Not run: the session stopped here."}
    done = history + [{"role": "tool", "tool_call_id": "0", "content": "x"}]
    assert repair_history(done) == done


def test_workspace_refuses_binary_and_non_utf8_files(tmp_path):
    (tmp_path / "image.bin").write_bytes(b"\x00\x01")
    (tmp_path / "latin.txt").write_bytes(b"caf\xe9")
    workspace = Workspace(tmp_path, tmp_path.parent / "backups", lambda _c: None)
    for name in ("image.bin", "latin.txt"):
        with pytest.raises(WorkspaceError):
            workspace.write_file(name, "replacement")
    assert (tmp_path / "latin.txt").read_bytes() == b"caf\xe9"


def test_date_filter_uses_the_viewers_days(tmp_path):
    store = app.RunStore(tmp_path / "runs.sqlite3")
    for run_id, created in (("late", "2026-12-06T20:00:00.000+00:00"), ("noon", "2026-12-07T06:30:00.000+00:00"),
                            ("next", "2026-12-07T19:00:00.000+00:00")):
        store.begin_run({"id": run_id, "created_at": created, "mode": "single_gpu", "target": "r9700",
                         "model_name": "m", "lane_keys": ["r9700"], "request": {}})
    # India (+330 minutes): the 7th runs from 6 Dec 18:30 UTC to 7 Dec 18:30 UTC
    local = store.dashboard(start_date="2026-12-07", end_date="2026-12-07", tz_offset=330)
    assert sorted(r["id"] for r in local["recent_runs"]) == ["late", "noon"]
    assert [d["date"] for d in local["daily"]] == ["2026-12-07"]
    utc = store.dashboard(start_date="2026-12-07", end_date="2026-12-07")
    assert sorted(r["id"] for r in utc["recent_runs"]) == ["next", "noon"]


def test_dashboard_route_validates_the_offset(live_app):
    live = live_app()
    assert live.get("/api/dashboard?start_date=2026-12-07&tz_offset=330")[0] == 200
    assert live.get("/api/dashboard?tz_offset=9999")[0] == 400


def test_adding_the_source_column_keeps_every_old_run(tmp_path):
    path = tmp_path / "chatbot.sqlite3"
    store = app.RunStore(path)
    store.begin_run({"id": "old", "created_at": app.utc_now(), "mode": "single_gpu", "target": "r9700",
                     "model_name": "m", "lane_keys": ["r9700"], "request": {"keep": True}})
    with store.lock, store.connect() as connection:  # a database written by the previous version
        connection.execute("DROP INDEX idx_runs_source")
        connection.execute("ALTER TABLE runs DROP COLUMN source")
    assert datasafe.lacks_column(path, "runs", "source")
    upgraded = app.RunStore(path)
    assert not datasafe.lacks_column(path, "runs", "source")
    assert upgraded.get("old")["request"] == {"keep": True} and upgraded.get("old")["source"] is None
    with upgraded.connect() as connection:  # unchanged, so an older build still opens this database
        assert connection.execute("PRAGMA user_version").fetchone()[0] == app.RUN_SCHEMA_VERSION == 2


# --------------------------------------------------------------------- stages, and runs that stop early

@pytest.mark.parametrize("text, done", [
    ("Did it.\n\nSTAGE DONE: the scanner works. NEXT: downloads", "the scanner works. NEXT: downloads"),
    ("**STAGE DONE:** the scanner", "the scanner"), ("- Stage done - x", "x"), ("STAGE DONE", "(no details)"),
    ("STAGE DONE: a\nALL DONE", None), ("All done.", None), ("I will say STAGE DONE: later", None), ("", None)])
def test_the_end_of_a_stage_is_recognised(text, done):
    assert stage_done(text) == done


def test_work_in_stages(studio, tmp_path):
    session = run(studio, tmp_path / "stages", [
        WRITE, {"tools": [call("run_command", command="echo tested")]}, {"content": "STAGE DONE: a.py works. NEXT: b.py"},
        {"tools": [call("write_file", path="b.py", content="y = 1\n")]}, {"content": "STAGE DONE: b.py. NEXT: the end"},
        {"tools": [call("run_command", command="echo again")]}, {"content": "STAGE DONE: b.py works. NEXT: check"},
        LOOK, {"content": "Built it.\nALL DONE"},
        LOOK, submit("pass")], stages=True, verify=True, command_mode="auto")
    assert session["status"] == "completed", session["error"]
    notes = [e["text"] for e in session["events"] if e["kind"] == "note" and e["level"] == "ok"]
    assert notes == ["Stage finished: a.py works. NEXT: b.py", "Stage finished: b.py works. NEXT: check"]
    asked = [r["messages"][-1]["content"] for r in studio.model.requests if r["messages"][-1]["role"] == "user"]
    assert "next stage" in asked[1] and "ran nothing" in asked[2] and "next stage" in asked[3]  # b.py was not tested at first
    assert len(reviews(session)) == 1  # one review, of the whole
    assert "Work in stages" in studio.model.requests[0]["messages"][0]["content"]


def test_stages_that_do_nothing_come_to_an_end(studio, tmp_path):
    session = run(studio, tmp_path / "idle", [WRITE] + [{"content": "STAGE DONE: nothing"}] * 30, stages=True)
    assert session["status"] == "incomplete" and "without doing anything" in session["error"]


def test_without_stages_nothing_changes(studio, tmp_path):
    session = run(studio, tmp_path / "plain", [WRITE, {"content": "STAGE DONE: a. NEXT: b"}])
    assert session["status"] == "completed" and "Work in stages" not in studio.model.requests[0]["messages"][0]["content"]


@pytest.mark.parametrize("verdict", ["pass", "fail"])
def test_work_cut_short_is_reviewed_but_never_called_complete(studio, tmp_path, verdict):
    session = run(studio, tmp_path / "cut", [WRITE, LOOK, submit(verdict, met=verdict == "pass")], verify=True, max_steps=1)
    assert session["status"] == "incomplete" and "step limit" in session["error"]
    assert [r["verdict"] for r in reviews(session)] == [verdict] and session["result"]["unfinished"]
    assert "stopped before finishing" in studio.model.requests[1]["messages"][1]["content"]
    # carrying on is reviewed as usual
    studio.model.script = [{"tools": [call("edit_file", path="a.py", old_string="x = 1", new_string="x = 2")]}, DONE, LOOK,
                           submit("pass")]
    studio.post(f"/api/coding-agent/sessions/{session['id']}/messages", {"message": "Continue", "max_steps": 20})
    after = wait(studio, session["id"])
    assert after["status"] == "completed" and not after["result"].get("unfinished"), after["error"]


def test_a_stop_by_the_user_or_before_any_change_is_not_reviewed(studio, tmp_path):
    session = run(studio, tmp_path / "early", [LOOK], verify=True, max_steps=1)
    assert session["status"] == "incomplete" and not reviews(session)
    blocked = run(studio, tmp_path / "blocked", [WRITE, {"content": "BLOCKED: which colour?"}], verify=True)
    assert blocked["status"] == "incomplete" and not reviews(blocked)


def test_an_interrupted_session_is_reviewed_when_it_goes_on(studio, tmp_path):
    session = run(studio, tmp_path / "power", [WRITE, DONE])
    agent = studio.state.coding_agent
    with agent._db() as db:
        db.execute("UPDATE coding_sessions SET status = 'interrupted'")
        db.execute("DELETE FROM coding_state")  # nothing was saved when the power went
    studio.model.script = [{"content": "It was all there."}, LOOK, submit("pass")]
    studio.post(f"/api/coding-agent/sessions/{session['id']}/messages", {"message": "Continue", "verify": True})
    after = wait(studio, session["id"])
    assert after["status"] == "completed" and len(reviews(after)) == 1


# --------------------------------------------------------------------- the review loop

def submit(verdict="pass", met=True, issues=(), **extra):
    return {"tools": [call("submit_review", verdict=verdict, summary="Checked.", issues=list(issues), requirements=[
        {"requirement": "Build a greeter package", "met": met, "evidence": "a.py"}], **extra)]}


WRITE = {"tools": [call("write_file", path="a.py", content="x = 1\n")]}
DONE = {"content": "Built it."}
LOOK = {"tools": [call("read_file", path="a.py")]}


def reviews(session):
    return [e for e in session["events"] if e["kind"] == "review"]


def test_the_reviewers_findings_go_back_to_the_developer_until_it_passes(studio, tmp_path):
    folder = tmp_path / "loop"
    session = run(studio, folder, [
        WRITE, DONE,
        LOOK, submit("fail", met=False, issues=[{"severity": "must_fix", "file": "a.py", "problem": "x must be 2"}]),
        {"tools": [call("edit_file", path="a.py", old_string="x = 1", new_string="x = 2")]}, {"content": "Set x to 2."},
        LOOK, submit("pass"),
    ], verify=True)
    assert session["status"] == "completed", session["error"]
    assert (folder / "a.py").read_text() == "x = 2\n"
    assert [(r["verdict"], r["round"]) for r in reviews(session)] == [("fail", 1), ("pass", 2)]
    assert session["result"]["verdict"] == "pass" and session["result"]["rounds"] == 2
    fix, second_review = studio.model.requests[4], studio.model.requests[6]
    assert "x must be 2" in fix["messages"][-1]["content"]
    assert fix["messages"][1]["content"] == "Build a greeter package"  # the developer's own conversation goes on
    assert [m["role"] for m in second_review["messages"]] == ["system", "user"]  # the reviewer's starts afresh
    assert "x must be 2" in second_review["messages"][1]["content"]
    offered = {t["function"]["name"] for t in second_review["tools"]}
    assert "submit_review" in offered and not offered & {"write_file", "edit_file", "delete_file", "make_directory"}


def test_work_that_never_passes_is_not_called_completed(studio, tmp_path):
    bad = submit("fail", met=False)
    session = run(studio, tmp_path / "bad", [WRITE, DONE, LOOK, bad, {"content": "I disagree."}, LOOK, bad],
                  verify=True, review_rounds=2)
    assert session["status"] == "incomplete" and "after 2 review(s)" in session["error"]
    assert len(reviews(session)) == 2
    # a question afterwards changes nothing, so it neither reviews again nor turns the failure into a success
    studio.model.script = [{"content": "It is a greeter."}]
    studio.post(f"/api/coding-agent/sessions/{session['id']}/messages", {"message": "What is it?"})
    after = wait(studio, session["id"])
    assert after["status"] == "incomplete" and "still open" in after["error"] and len(reviews(after)) == 2


def test_a_review_without_a_verdict_is_not_a_pass(studio, tmp_path):
    session = run(studio, tmp_path / "vague", [WRITE, DONE, LOOK] + [{"content": "Looks nice."}] * 4, verify=True)
    assert session["status"] == "incomplete" and reviews(session)[0]["verdict"] == "unclear"


def test_a_reviewer_must_look_and_cannot_change_files(studio, tmp_path):
    folder = tmp_path / "strict"
    session = run(studio, folder, [
        WRITE, DONE,
        submit("pass"), {"content": "VERDICT: PASS"},  # neither counts: it has not opened a file
        {"tools": [call("write_file", path="a.py", content="hacked")]}, LOOK, submit("pass"),
    ], verify=True)
    assert session["status"] == "completed", session["error"]
    assert (folder / "a.py").read_text() == "x = 1\n"
    failed = [e for e in tool_events(session) if e["status"] == "failed"]
    assert [e["name"] for e in failed] == ["submit_review", "write_file"]


def test_a_reviewer_that_cannot_run_leaves_the_work_unconfirmed(studio, tmp_path):
    studio.state.manager.models_by_id["second"] = app.ModelConfig("second", "missing.gguf")
    original = studio.state._coding_agent_validate
    studio.state.coding_agent._validate = lambda options: original({**options, "reviewer": None})
    session = run(studio, tmp_path / "gone", [WRITE, DONE], verify=True, reviewer={"model": "second"})
    assert session["status"] == "incomplete" and "could not run" in session["error"], session
    assert (tmp_path / "gone" / "a.py").exists()


def test_files_made_by_a_command_are_reviewed_too(studio, tmp_path):
    session = run(studio, tmp_path / "shell", [
        {"tools": [call("run_command", command="echo hi>made.txt")]}, DONE,
        {"tools": [call("read_file", path="made.txt")]}, submit("pass")], verify=True, command_mode="auto")
    assert session["status"] == "completed" and session["result"]["verdict"] == "pass"
    assert "made.txt" in studio.model.requests[2]["messages"][1]["content"]


def test_a_verdict_must_agree_with_its_findings():
    unmet = read_review({"verdict": "pass", "requirements": [{"requirement": "tests", "met": "no"}]})
    assert unmet["verdict"] == "fail"
    assert read_review({"verdict": "pass", "requirements": '[{"requirement": "r", "met": true}]',
                        "issues": [{"severity": "minor", "problem": "naming"}]})["verdict"] == "pass"
    assert read_review({"verdict": "PASS", "requirements": ["r"],
                        "issues": ["crashes on empty input"]})["verdict"] == "fail"
    for wrong in ({"verdict": "ok"}, {"verdict": "pass", "requirements": []}):
        with pytest.raises(WorkspaceError):
            read_review(wrong)


# --------------------------------------------------------------------- finishing in one go

def test_the_agent_carries_on_while_its_task_list_is_unfinished(studio, tmp_path):
    steps = [{"step": "Write a.py", "status": "done"}, {"step": "Write b.py", "status": "pending"}]
    session = run(studio, tmp_path / "plan", [
        {"tools": [call("update_plan", items=steps), WRITE["tools"][0]]},
        {"content": "I wrote a.py. Shall I go on?"},
        {"tools": [call("write_file", path="b.py", content="y = 2\n"),
                   call("update_plan", items=[{**s, "status": "done"} for s in steps])]},
        DONE])
    assert session["status"] == "completed", session["error"]
    assert "Write b.py" in studio.model.requests[2]["messages"][-1]["content"]
    assert [item["status"] for item in session["plan"]] == ["done", "done"]


def test_a_blocked_agent_stops_and_says_why(studio, tmp_path):
    session = run(studio, tmp_path / "blocked", [
        {"tools": [call("update_plan", items=[{"step": "Deploy", "status": "pending"}])]},
        {"content": "BLOCKED: I need the server's address."}], verify=True)
    assert session["status"] == "incomplete" and "server's address" in session["error"]


def test_a_model_going_in_circles_is_stopped_long_before_the_step_limit(studio, tmp_path):
    folder = tmp_path / "circles"
    folder.mkdir()
    for name in "abc":
        (folder / f"{name}.txt").write_text(name * 50)
    cycle = [{"tools": [call("read_file", path=f"{name}.txt")]} for name in "abc"] * 30
    session = run(studio, folder, cycle)
    assert session["status"] == "incomplete" and "repeating itself" in session["error"]
    assert 20 < len(studio.model.requests) < 60
    assert any("repeating calls" in str(m.get("content")) for r in studio.model.requests for m in r["messages"])
    assert "Unchanged since" in tool_events(session)[3]["output"]  # not sent a second time


def test_the_model_keeps_what_it_has_read_until_memory_is_compacted(studio, tmp_path):
    """The failure this replaces: at half the window, every older tool result was blanked on every turn, so the model
    read the same three files over and over."""
    folder = tmp_path / "memory"
    folder.mkdir()
    for index in range(8):
        (folder / f"f{index}.py").write_text(f"def needle_{index}():\n    return {index}\n" + "# filler line\n" * 500)
    session = run(studio, folder, [WRITE] + [{"tools": [call("read_file", path=f"f{i}.py")]} for i in range(8)] + [DONE])
    assert session["status"] == "completed", session["error"]
    compactions = [e for e in session["events"] if e["kind"] == "compaction"]
    assert compactions and all(e["after"] < e["before"] * 0.75 for e in compactions)
    turns = [r["messages"] for r in studio.model.requests
             if not str(r["messages"][-1].get("content")).endswith(memory.NOTES_REQUEST)]
    restarts = 0
    for earlier, later in zip(turns, turns[1:]):
        if later[:len(earlier)] != earlier:  # everything sent before is sent again unchanged, or is compacted in one go
            restarts += 1
    assert restarts == len(compactions) <= 3
    for index, messages in enumerate(turns[2:]):  # the file just read is always in full view
        assert f"needle_{index}" in json.dumps(messages[-2:])  # a nudge may follow it
    final = json.dumps(turns[-1])
    assert "Build a greeter package" in final and "a.py (1 lines)" in final  # the request, and the file it wrote
    with studio.state.coding_agent._db() as db:
        archived = db.execute("SELECT messages FROM coding_archive ORDER BY id LIMIT 1").fetchone()[0]
    assert "needle_0" in archived  # nothing is lost
    assert session["context"]["window"] == 16384 and 0 < session["context"]["used"] < 16384


def test_reading_many_files_at_once_cannot_push_them_out_of_memory(studio, tmp_path):
    folder = tmp_path / "many"
    folder.mkdir()
    for index in range(8):
        (folder / f"f{index}.py").write_text(f"needle_{index} = 1\n" + "# filler line\n" * 500)
    session = run(studio, folder, [{"tools": [call("read_file", path=f"f{i}.py") for i in range(8)]}, WRITE, DONE])
    reads = [e["status"] for e in tool_events(session) if e["name"] == "read_file"]
    done = reads.count("completed")
    assert 3 <= done < 8 and reads == ["completed"] * done + ["postponed"] * (8 - done)
    seen = json.dumps(studio.model.requests[1]["messages"])
    assert all(f"needle_{i}" in seen for i in range(done))  # what was read is still there on the next turn
    assert not [e for e in session["events"] if e["kind"] == "compaction"]


def test_a_prompt_the_server_calls_too_long_is_compacted_and_retried(studio, tmp_path):
    calls = []
    original = studio.state.coding_agent._complete

    def flaky(*args):
        calls.append(1)
        if len(calls) == 3:
            raise RuntimeError("HTTP 400: request (40000 tokens) exceeds the available context size")
        return original(*args)

    studio.state.coding_agent._complete = flaky
    session = run(studio, tmp_path / "long", [WRITE, LOOK, DONE])
    assert session["status"] == "completed", session["error"]
    assert [e["kind"] for e in session["events"]].count("compaction") == 1


def test_memory_compaction_keeps_the_request_and_never_orphans_a_tool_result():
    big = "x" * 3000
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "the task"}]
    for index in range(12):
        messages.append({"role": "assistant", "content": "", "tool_calls": [{"id": str(index), "type": "function",
                         "function": {"name": "read_file", "arguments": "{}"}}]})
        messages.append({"role": "tool", "tool_call_id": str(index), "content": big})
    plan = [{"step": "one", "status": "done"}, {"step": "two", "status": "pending"}]
    shorter = memory.compact(messages, 8000, 3.2, ["the task"], plan=plan, files=["a.py (3 lines): def f()"], notes="n0te")
    assert memory.size_chars(shorter) < memory.size_chars(messages) / 2
    assert [m["role"] for m in shorter[:2]] == ["system", "user"]
    for wanted in ("the task", "[x] one", "[ ] two", "def f()", "n0te"):
        assert wanted in shorter[1]["content"]
    calls = {c["id"] for m in shorter for c in m.get("tool_calls", [])}
    assert {m["tool_call_id"] for m in shorter if m["role"] == "tool"} <= calls
    again = memory.compact(shorter, 8000, 3.2, ["the task"], keep_tail=False)
    assert sum(bool(m.get(memory.MEMORY_TAG)) for m in again) == 1  # summaries never pile up
    assert not any(key.startswith("_") for m in memory.outgoing(again) for key in m)
    long = memory.clip_list(["first " + "a" * 9000, "b" * 9000, "last " + "c" * 9000], 4000)
    assert long[0].startswith("first") and long[-1].startswith("last") and sum(map(len, long)) < 4300


def test_long_command_output_keeps_every_distinct_problem():
    noise = "".join(f"test_{i} ... ok\n" for i in range(3000))
    output = ("Exit code 1.\n" + noise + "ValueError: bad date\n" + "PermissionError: file in use\n" * 40 + noise
              + "FAILED (errors=41)\n")
    short = memory.condense(output, 4000)
    assert len(short) < 4300 and short.endswith("FAILED (errors=41)\n")
    assert "ValueError: bad date\n" in short and "PermissionError: file in use  (x40)" in short
    assert memory.condense("fine", 4000) == "fine"
    passing = "".join(f"test_raises_error_{i} (t.ValueError) ... ok\n" for i in range(300))
    assert "Problem lines" not in memory.condense(passing, 4000)


def test_only_a_reply_that_repeats_itself_is_stopped():
    def stops(kind, text):
        echo = memory.Echo()
        return any([echo.heard(kind, text[i:i + 20]) for i in range(0, len(text), 20)])

    thought = "However, files are read line by line. If it returns a string, it is not efficient. Let me check again.\n\n"
    source = Path(app.__file__).read_text(encoding="utf-8")
    assert stops("reasoning", thought * 150) and stops("tool", "0,0,0,0,\\n" * 2000)
    assert not any(stops(kind, source) for kind in memory.Echo.LIMITS)
    assert not stops("reasoning", thought * 20)  # a few repeats are normal
    rows = "".join(f'{{"id": {i}, "name": "item {i}", "price": {i * 37 % 1000}}},\n' for i in range(1500))
    assert not stops("tool", rows)  # generated data


def test_a_reply_that_repeats_itself_is_cut_short_and_the_work_goes_on(studio, tmp_path):
    stuck = {"reasoning": "Let me check whether there is any other way to do this. " * 2000}
    session = run(studio, tmp_path / "stuck", [stuck, WRITE, DONE])
    assert session["status"] == "completed"
    replies = [e for e in session["events"] if e["kind"] == "assistant"]
    assert replies[0]["finish_reason"] == "repetition" and len(replies[0]["reasoning"]) < 12_000
    retry = studio.model.requests[1]
    assert "repeated itself" in retry["messages"][-1]["content"]
    assert "any other way" not in json.dumps(retry["messages"])

    session = run(studio, tmp_path / "stuck2", [stuck, stuck, stuck])
    assert session["status"] == "incomplete" and "repeating itself" in session["error"]


def test_a_model_that_only_thinks_stops_being_asked_to(studio, tmp_path):
    pondering = {"reasoning": "On the one hand. On the other.", "finish": "length"}
    look = {"tools": [call("list_files", path=".")]}
    session = run(studio, tmp_path / "ponder", [WRITE, pondering, look, pondering, look, DONE])
    assert session["status"] == "completed"
    thinks = [r.get("chat_template_kwargs", {}).get("enable_thinking", True) for r in studio.model.requests]
    assert thinks == [True, True, False, True, False, False]
    assert "used all its space thinking" in studio.model.requests[2]["messages"][-1]["content"]


def test_a_reviewer_that_gets_stuck_is_told_that_doubt_counts_against_the_work(studio, tmp_path):
    pondering = {"reasoning": "Is it met? Maybe. Maybe not.", "finish": "length"}
    session = run(studio, tmp_path / "doubt", [WRITE, DONE, LOOK, pondering, submit("pass")], verify=True)
    nudge = studio.model.requests[-1]["messages"][-1]["content"]
    assert "counts against the work" in nudge and "not met" in nudge
    assert session["status"] == "completed"


def test_a_mangled_argument_name_in_a_review_is_understood():
    review = read_review({"verdict": "pass", "summary": "ok",
                          "issues=[],requirements": [{"requirement": "a", "met": True, "evidence": "x.py"}]})
    assert review["verdict"] == "pass" and review["requirements"][0]["requirement"] == "a"


def test_token_estimates_follow_the_model():
    meter = memory.Meter()
    sent = [{"role": "user", "content": "word " * 2000}]
    meter.sending(sent)
    meter.reported(2500)
    assert abs(meter.tokens(sent) - 2500) < 10
    meter.reported(None)
    assert memory.prompt_limit(32768) + memory.output_reserve(32768) == 32768


def test_small_models_task_lists_are_understood():
    assert memory.read_plan(["a", {"content": "b", "status": "Completed"}]) == [
        {"step": "a", "status": "pending"}, {"step": "b", "status": "done"}]
    assert memory.read_plan('[{"step": "c", "status": "in progress"}]') == [{"step": "c", "status": "in_progress"}]
    for wrong in (None, [], [{"status": "done"}]):
        with pytest.raises(ValueError):
            memory.read_plan(wrong)


def test_a_file_read_page_by_page_may_be_replaced(tmp_path):
    (tmp_path / "long.txt").write_text("".join(f"line {i}\n" for i in range(3000)))
    workspace = Workspace(tmp_path, tmp_path.parent / "backups", lambda _c: None)
    workspace.read_limit = 10_000
    workspace.read_file("long.txt")
    with pytest.raises(WorkspaceError):
        workspace.write_file("long.txt", "new\n")
    offset = 1
    while "end of the file" not in (page := workspace.read_file("long.txt", offset)):
        offset = int(page.rsplit("offset=", 1)[1].split()[0])
    workspace.write_file("long.txt", "new\n")
    assert (tmp_path / "long.txt").read_text() == "new\n"


def test_a_reviewer_that_can_never_fit_is_refused_before_any_work(studio, tmp_path):
    studio.state.config.policy.auto_load_models = True
    studio.state.manager.models_by_id["giant"] = app.ModelConfig("giant", "giant.gguf", size_gb=500)

    def refuse(name, lane, context=0, **_options):
        raise app.AppError(f"{name} needs 500 GB")

    studio.state.manager.check_placeable = refuse
    status, reply = studio.post("/api/coding-agent/sessions", request_for(
        studio, tmp_path / "early", verify=True, reviewer={"model": "giant", "lane": "9070xt"}))
    assert status == 400 and reply["error"].startswith("Reviewer: ") and not (tmp_path / "early").exists()
    assert not studio.model.requests
