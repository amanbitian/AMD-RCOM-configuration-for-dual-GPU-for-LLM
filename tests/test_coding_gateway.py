"""Exercise the agent gateway without loading a model or requiring GPU hardware."""
from __future__ import annotations

import io
import json
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from urllib.error import HTTPError

import pytest

import app
from dual_gpu_setup.context_telemetry import ContextTelemetry
from dual_gpu_setup.config import LaneConfig, ModelConfig, load_config
from dual_gpu_setup.lmstudio import RuntimeInfo
from dual_gpu_setup.server import LlamaServerProcess


@pytest.fixture
def gateway(tmp_path):
    config = load_config(Path(__file__).resolve().parents[1] / "example.dual_gpu.toml")
    store = app.RunStore(tmp_path / "runs.sqlite3")
    lane = LaneConfig("r9700", "R9700", "R9700", 32, 8081)
    process = SimpleNamespace(base_url="http://backend", device="ROCm0", ctx_size=32768)
    handle = app.ServerHandle("r9700", ModelConfig("test-model", "test.gguf", reasoning_budget=-1,
                                                 reasoning_mode="auto"), [lane], process)
    sampler = SimpleNamespace(
        latest=Mock(return_value=None), since=Mock(return_value=[]),
        capture=Mock(side_effect=AssertionError("Blocking GPU sampling on request path")),
    )
    manager = SimpleNamespace(lock=threading.Lock(), state="ready", handles={"r9700": handle},
                              deployment_id=None, mode="single_gpu", sampler=sampler, config=config,
                              _mark_dead_lanes=lambda: None, knows_model=lambda _name: False)
    state = SimpleNamespace(config=config, store=store, manager=manager,
                            chat=app.ChatService(manager, store))
    handler = object.__new__(app.RequestHandler)
    handler.server = SimpleNamespace(app_state=state)
    handler.headers = {}
    handler.wfile = io.BytesIO()
    handler.send_response = Mock()
    handler.send_header = Mock()
    handler.end_headers = Mock()
    handler._send_json = Mock()
    return handler, store, sampler


def test_stream_preserves_tool_calls_and_usage_without_blocking_sampling(gateway, monkeypatch):
    handler, store, sampler = gateway
    tool = {"index": 0, "id": "call_1", "type": "function",
            "function": {"name": "read_file", "arguments": '{"path":"app.py"}'}}
    chunks = [
        {"choices": [{"delta": {"tool_calls": [tool]}, "finish_reason": None}]},
        {"choices": [{"delta": {}, "finish_reason": "tool_calls"}],
         "usage": {"prompt_tokens": 40, "completion_tokens": 10, "total_tokens": 50},
         "timings": {"cache_n": 30, "prompt_n": 10, "predicted_n": 10, "predicted_ms": 400}},
        {"choices": [], "usage": None},
    ]
    wire = b"".join(b"data: " + json.dumps(c).encode() + b"\n\n" for c in chunks) + b"data: [DONE]\n\n"
    backend = Mock(return_value=io.BytesIO(wire))
    monkeypatch.setattr(app.urlrequest, "urlopen", backend)
    payload = {"model": "r9700", "stream": True, "messages": [{"role": "user", "content": "Inspect"}],
               "tools": [{"type": "function", "function": {"name": "read_file"}}], "temperature": 0.3}
    handler._proxy_openai_chat("/v1/r9700/developer/chat/completions", payload)
    sent = json.loads(backend.call_args.args[0].data)
    assert sent["tools"] == payload["tools"]
    assert sent["messages"] == payload["messages"]
    assert sent["temperature"] == 0.3
    assert sent["stream_options"]["include_usage"] is True
    assert "stream_options" not in payload
    assert handler.wfile.getvalue() == wire
    assert any(call.args == ("X-DGPU-API-Version", app.API_VERSION)
               for call in handler.send_header.call_args_list)
    run = store.get(store.recent(1)[0]["id"])
    assert run["status"] == "completed"
    assert run["finish_reason"] == "tool_calls"
    assert run["timing"]["time_to_first_token_ms"] is not None
    assert run["timing"]["tokens_per_second"] == 25
    assert run["usage"]["output_tokens"] == 10
    assert run["usage"]["tool_calls_total"] == 1  # accumulated across stream deltas
    assert run["usage"]["tool_calls_malformed"] == 0  # '{"path":"app.py"}' parses
    assert run["usage"]["tool_call_valid_rate"] == 1.0
    assert run["output_text"] is None
    assert run["request"]["messages"][0]["content_redacted"] is True
    sampler.capture.assert_not_called()


def test_streamed_tool_call_with_broken_json_args_is_counted_malformed(gateway, monkeypatch):
    handler, store, _ = gateway
    # Arguments arrive in two fragments that together are NOT valid JSON.
    chunks = [
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c1", "type": "function",
                                                "function": {"name": "edit", "arguments": '{"path":'}}]}}]},
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": 'oops'}}]},
                      "finish_reason": "tool_calls"}], "usage": {"completion_tokens": 8}},
    ]
    wire = b"".join(b"data: " + json.dumps(c).encode() + b"\n\n" for c in chunks) + b"data: [DONE]\n\n"
    monkeypatch.setattr(app.urlrequest, "urlopen", Mock(return_value=io.BytesIO(wire)))
    handler._proxy_openai_chat("/v1/r9700/developer/chat/completions",
                               {"stream": True, "messages": [], "tools": [{"type": "function"}]})
    run = store.get(store.recent(1)[0]["id"])
    assert run["usage"]["tool_calls_total"] == 1
    assert run["usage"]["tool_calls_malformed"] == 1
    assert run["usage"]["tool_call_valid_rate"] == 0.0


def test_invalid_grammar_is_rejected_before_calling_the_backend(gateway, monkeypatch):
    handler, store, _ = gateway
    backend = Mock()
    monkeypatch.setattr(app.urlrequest, "urlopen", backend)
    with pytest.raises(app.AppError, match="grammar"):
        handler._proxy_openai_chat("/v1/r9700/developer/chat/completions",
                                   {"messages": [], "grammar": 123})
    backend.assert_not_called()
    assert store.count_runs() == 0


def test_gateway_profiles_usage_and_keeps_context_metadata_off_the_wire(gateway, monkeypatch, tmp_path):
    handler, store, _ = gateway
    telemetry = ContextTelemetry(tmp_path / "context.sqlite3", enabled=True, thresholds=(70, 85, 95), retention_days=30)
    handler.server.app_state.chat.context = telemetry
    backend = Mock(return_value=io.BytesIO(json.dumps({
        "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 30000, "completion_tokens": 2, "prompt_tokens_details": {"cached_tokens": 4000}},
        "timings": {"predicted_per_second": 42},
    }).encode()))
    monkeypatch.setattr(app.urlrequest, "urlopen", backend)
    handler.headers = {"X-DGPU-Session": "context-check"}
    try:
        handler._proxy_openai_chat("/v1/r9700/developer/chat/completions", {
            "messages": [{"role": "user", "content": "private verification text"}], "max_tokens": 4096,
            "context_metadata": {"deferred_tool_tokens": 230, "compacted": True},
        })
        assert "context_metadata" not in json.loads(backend.call_args.args[0].data)
        telemetry.pending.join()
        item, = telemetry.query(session_id="context-check")
        assert item["run_id"] == store.recent(1)[0]["id"]
        assert item["pressure_threshold"] == 85
        assert item["cached_tokens"] == 4000
        assert item["reserve_shortfall"] == 1328
        assert item["deferred_tool_tokens"] == 230
        assert item["compaction_reported"]
        assert item["timing"]["tokens_per_second"] == 42
        assert "private verification text" not in json.dumps(item)
    finally:
        telemetry.close()


def test_structured_output_validation_rules():
    ok = app.ChatService._validate_structured_output
    ok({"grammar": "root ::= \"x\""})
    ok({"response_format": {"type": "json_object"}})
    ok({"response_format": {"type": "json_schema", "json_schema": {"name": "s", "schema": {}}}})
    for bad, match in [
        ({"grammar": ""}, "grammar"),
        ({"grammar": 5}, "grammar"),
        ({"response_format": {"type": "xml"}}, "response_format.type"),
        ({"response_format": {"type": "json_schema"}}, "json_schema"),
        ({"grammar": "root ::= \"x\"", "response_format": {"type": "json_object"}}, "not both"),
    ]:
        with pytest.raises(ValueError, match=match):
            app.ChatService._validate_structured_output(bad)


def test_tool_call_stats_classifies_each_call():
    stats = app.ChatService._tool_call_stats([
        {"function": {"name": "read", "arguments": '{"p":"a"}'}},  # valid
        {"function": {"name": "noargs", "arguments": ""}},          # valid (no-arg call)
        {"function": {"name": "edit", "arguments": "{broken"}},    # malformed JSON
        {"function": {"arguments": '{"p":1}'}},                      # malformed: no name
    ])
    assert stats["tool_calls_total"] == 4
    assert stats["tool_calls_malformed"] == 2
    assert stats["tool_call_valid_rate"] == 0.5
    assert app.ChatService._tool_call_stats(None)["tool_call_valid_rate"] is None


@pytest.mark.parametrize("stream", [False, True])
def test_response_and_opt_out_preserved(gateway, monkeypatch, stream):
    handler, store, sampler = gateway
    handler.headers = {"X-DGPU-Capture-Content": "true"}
    result = {"choices": [{"message": {"content": "ok"}, "delta": {"content": "ok"},
                           "finish_reason": "stop"}], "usage": {"completion_tokens": 1}}
    wire = ("data: " + json.dumps(result) + "\n\ndata: [DONE]\n\n" if stream else json.dumps(result)).encode()
    backend = Mock(return_value=io.BytesIO(wire))
    monkeypatch.setattr(app.urlrequest, "urlopen", backend)
    handler._proxy_openai_chat("/v1/r9700/developer/chat/completions", {
        "stream": stream, "stream_options": {"include_usage": False}, "messages": [],
    })
    assert json.loads(backend.call_args.args[0].data)["stream_options"]["include_usage"] is False
    run = store.get(store.recent(1)[0]["id"])
    assert run["output_text"] == "ok"
    assert run["status"] == "completed"
    sampler.capture.assert_not_called()


def test_missing_pinned_lane_never_falls_back_to_other_model(gateway, monkeypatch):
    handler, store, _ = gateway
    backend = Mock()
    monkeypatch.setattr(app.urlrequest, "urlopen", backend)
    with pytest.raises(app.AppError, match="not loaded"):
        handler._proxy_openai_chat("/v1/9070xt/qa/chat/completions", {"model": "r9700"})
    backend.assert_not_called()
    assert store.count_runs() == 0


def test_backend_failure_does_not_block_on_sampling(gateway, monkeypatch):
    handler, store, sampler = gateway
    monkeypatch.setattr(app.urlrequest, "urlopen", Mock(side_effect=HTTPError(
        "http://backend", 400, "bad context", {}, io.BytesIO(b"context exceeded"))))
    with pytest.raises(app.AppError, match="context exceeded"):
        handler._proxy_openai_chat("/v1/r9700/developer/chat/completions", {"messages": []})
    assert store.recent(1)[0]["status"] == "failed"
    sampler.capture.assert_not_called()


@pytest.mark.parametrize("budget,mode,expected", [(1024, None, "on"), (0, None, "off"),
                                                 (4096, "auto", "auto"), (4096, "off", "off")])
def test_reasoning_selector_reaches_server_command(tmp_path, monkeypatch, budget, mode, expected):
    config = load_config(Path(__file__).resolve().parents[1] / "example.dual_gpu.toml")
    model_path = tmp_path / "model.gguf"
    model_path.touch()
    source = ModelConfig("test", str(model_path))
    manager = object.__new__(app.DeploymentManager)
    manager.config = config
    manager._model = lambda _: source
    raw = {"model": "test", "context_window": 32768, "reasoning_budget": budget}
    if mode is not None:
        raw["reasoning_mode"] = mode
    model, context = manager._configured_model(raw, 32)
    monkeypatch.setattr("dual_gpu_setup.server.server_binary", lambda *_: Path("llama-server.exe"))
    process = LlamaServerProcess(config=config, backend="rocm", device="ROCm0", port=8081,
                                 model=model, model_path=model_path, ctx_size=context,
                                 host="127.0.0.1", run_dir=tmp_path)
    command = process.build_command()
    assert command[command.index("--reasoning") + 1] == expected
    assert command[command.index("--reasoning-budget") + 1] == str(budget)


def test_speculative_draft_flags_reach_server_command(tmp_path, monkeypatch):
    config = load_config(Path(__file__).resolve().parents[1] / "example.dual_gpu.toml")
    model_path = tmp_path / "model.gguf"
    model_path.touch()
    draft_path = tmp_path / "draft.gguf"
    draft_path.touch()
    model = ModelConfig("test", str(model_path), draft_model=str(draft_path),
                        draft_max=6, draft_min=1, draft_p_min=0.8, draft_gpu_layers=40)
    monkeypatch.setattr("dual_gpu_setup.server.server_binary", lambda *_: Path("llama-server.exe"))
    process = LlamaServerProcess(config=config, backend="rocm", device="ROCm0", port=8081,
                                 model=model, model_path=model_path, ctx_size=16384,
                                 host="127.0.0.1", run_dir=tmp_path)
    command = process.build_command()
    assert command[command.index("--model-draft") + 1] == str(draft_path)
    assert command[command.index("--gpu-layers-draft") + 1] == "40"
    assert command[command.index("--device-draft") + 1] == "ROCm0"  # shares the target's lane
    assert command[command.index("--draft-max") + 1] == "6"
    assert command[command.index("--draft-min") + 1] == "1"
    assert command[command.index("--draft-p-min") + 1] == "0.8"


def test_no_draft_flags_when_speculation_disabled(tmp_path, monkeypatch):
    config = load_config(Path(__file__).resolve().parents[1] / "example.dual_gpu.toml")
    model_path = tmp_path / "model.gguf"
    model_path.touch()
    monkeypatch.setattr("dual_gpu_setup.server.server_binary", lambda *_: Path("llama-server.exe"))
    process = LlamaServerProcess(config=config, backend="rocm", device="ROCm0", port=8081,
                                 model=ModelConfig("test", str(model_path)), model_path=model_path,
                                 ctx_size=16384, host="127.0.0.1", run_dir=tmp_path)
    command = process.build_command()
    assert "--model-draft" not in command
    assert "--device-draft" not in command


def test_embedded_mtp_uses_modern_runtime_flags(tmp_path, monkeypatch):
    config = load_config(Path(__file__).resolve().parents[1] / "example.dual_gpu.toml")
    model_path = tmp_path / "model.gguf"
    model_path.touch()
    model = ModelConfig(
        "test", str(model_path), spec_type="draft-mtp", draft_max=2, draft_p_min=0.1
    )
    modern_flags = frozenset({
        "--spec-type", "--spec-draft-n-max", "--spec-draft-n-min",
        "--spec-draft-p-min", "--fit", "--load-mode", "--cache-ram",
    })
    monkeypatch.setattr(
        LlamaServerProcess,
        "runtime",
        lambda _: RuntimeInfo("llama-server.exe", "llama.cpp", flags=modern_flags),
    )
    process = LlamaServerProcess(
        config=config, backend="rocm", device="ROCm0", port=8081, model=model,
        model_path=model_path, ctx_size=16384, host="127.0.0.1", run_dir=tmp_path,
    )
    command = process.build_command()
    assert command[command.index("--spec-type") + 1] == "draft-mtp"
    assert command[command.index("--spec-draft-n-max") + 1] == "2"
    assert command[command.index("--spec-draft-p-min") + 1] == "0.1"
    assert "--model-draft" not in command
    assert "--spec-draft-model" not in command


def test_speculative_acceptance_rate_from_backend_timings():
    timing = app.ChatService._normalize_timing(
        {"timings": {"predicted_ms": 1000, "draft_n": 20, "draft_n_accepted": 15}},
        {"output_tokens": 50}, 2)
    assert timing["draft_tokens"] == 20
    assert timing["draft_accepted_tokens"] == 15
    assert timing["draft_acceptance_rate"] == 0.75
    # No draft model loaded -> no speculative stats, never a fabricated zero.
    plain = app.ChatService._normalize_timing({"timings": {"predicted_ms": 1000}}, {"output_tokens": 50}, 2)
    assert plain["draft_tokens"] is None
    assert plain["draft_acceptance_rate"] is None


def test_gateway_archives_full_conversation_while_metrics_db_stays_redacted(gateway, monkeypatch, tmp_path):
    handler, store, _ = gateway
    history = app.ChatHistoryStore(tmp_path / "hist.sqlite3", enabled=True)
    handler.server.app_state.chat.history = history
    wire = (b'data: {"choices":[{"delta":{"content":"hel"}}]}\n\n'
            b'data: {"choices":[{"delta":{"content":"lo"},"finish_reason":"stop"}],'
            b'"usage":{"prompt_tokens":5,"completion_tokens":2}}\n\ndata: [DONE]\n\n')
    monkeypatch.setattr(app.urlrequest, "urlopen", Mock(return_value=io.BytesIO(wire)))
    handler._proxy_openai_chat("/v1/r9700/developer/chat/completions",
                               {"stream": True, "messages": [{"role": "user", "content": "hi"}]})
    history.flush()

    turns = history.query(include_content=True)
    assert len(turns) == 1
    assert turns[0]["messages"] == [{"role": "user", "content": "hi"}]  # full input archived
    assert turns[0]["output_text"] == "hello"  # reassembled from stream, even without capture header
    assert turns[0]["input_tokens"] == 5 and turns[0]["output_tokens"] == 2

    run = store.get(store.recent(1)[0]["id"])  # metrics DB stays redacted
    assert run["output_text"] is None
    assert run["request"]["messages"][0]["content_redacted"] is True
    history.close()


def test_gateway_no_history_header_skips_archive(gateway, monkeypatch, tmp_path):
    handler, store, _ = gateway
    history = app.ChatHistoryStore(tmp_path / "hist.sqlite3", enabled=True)
    handler.server.app_state.chat.history = history
    handler.headers = {"X-DGPU-No-History": "true"}
    monkeypatch.setattr(app.urlrequest, "urlopen",
                        Mock(return_value=io.BytesIO(b"data: [DONE]\n\n")))
    handler._proxy_openai_chat("/v1/r9700/developer/chat/completions",
                               {"stream": True, "messages": [{"role": "user", "content": "secret"}]})
    history.flush()
    assert history.query() == []  # per-request opt-out honored
    history.close()


def test_handle_counts_inflight_requests_and_drain_times_out():
    import time
    handle = app.ServerHandle("r9700", ModelConfig("m", "x.gguf"), [], SimpleNamespace())
    assert handle.inflight == 0
    assert handle.drain(0.1) is True  # idle -> drains immediately
    release = threading.Event()

    def hold():
        with handle.serving():
            release.wait(2)

    worker = threading.Thread(target=hold)
    worker.start()
    time.sleep(0.05)
    assert handle.inflight == 1
    assert handle.drain(0.1) is False  # still busy past the timeout -> caller stops anyway
    release.set()
    worker.join()
    assert handle.inflight == 0
    assert handle.drain(0.1) is True


def test_deployment_change_drains_a_busy_lane_before_stopping_it():
    import time
    config = load_config(Path(__file__).resolve().parents[1] / "example.dual_gpu.toml")
    manager = object.__new__(app.DeploymentManager)
    manager.config = config
    order: list[str] = []
    process = SimpleNamespace(stop=lambda: order.append("stopped"))
    handle = app.ServerHandle("r9700", ModelConfig("m", "x.gguf"), [], process)
    release = threading.Event()

    def hold():
        with handle.serving():
            order.append("serving")
            release.wait(2)
        order.append("done")

    worker = threading.Thread(target=hold)
    worker.start()
    time.sleep(0.05)
    stopper = threading.Thread(target=lambda: manager._stop_handle(handle))
    stopper.start()
    time.sleep(0.1)
    assert "stopped" not in order  # the in-flight request is draining, server not yet killed
    release.set()
    worker.join()
    stopper.join()
    assert order.index("done") < order.index("stopped")  # request finished before the stop


def test_completions_proxy_forwards_to_lane_without_recording_a_run(gateway, monkeypatch):
    handler, store, sampler = gateway
    body = json.dumps({"choices": [{"text": "print(1)"}]}).encode()
    backend = Mock(return_value=io.BytesIO(body))
    monkeypatch.setattr(app.urlrequest, "urlopen", backend)
    handler._proxy_openai_completions("/v1/r9700/autocomplete/completions",
                                      {"prompt": "def f():", "max_tokens": 8})
    sent = backend.call_args.args[0]
    assert sent.full_url == "http://backend/v1/completions"  # raw FIM endpoint, not chat
    assert json.loads(sent.data)["prompt"] == "def f():"
    assert handler.wfile.getvalue() == body
    # Autocomplete must stay cheap: no run row, no GPU sampling, no history overhead.
    assert store.count_runs() == 0
    sampler.capture.assert_not_called()


def test_completions_archive_full_request_output_and_telemetry(gateway, monkeypatch, tmp_path):
    handler, store, sampler = gateway
    history = app.ChatHistoryStore(tmp_path / "autocomplete.sqlite3", enabled=True)
    handler.server.app_state.chat.history = history
    body = json.dumps({
        "choices": [{"text": "print(1)", "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
        "timings": {"predicted_ms": 100},
    }).encode()
    monkeypatch.setattr(app.urlrequest, "urlopen", Mock(return_value=io.BytesIO(body)))

    handler._proxy_openai_completions(
        "/v1/r9700/autocomplete/completions", {"prompt": "def f():", "max_tokens": 8}
    )
    history.flush()

    turn = history.query(include_content=True)[0]
    assert turn["model_name"] == "test-model" and turn["target"] == "r9700"
    assert turn["request"]["prompt"] == "def f():"
    assert turn["output_text"] == "print(1)"
    assert turn["input_tokens"] == 5 and turn["output_tokens"] == 3
    assert turn["status"] == "completed" and isinstance(turn["resources"], dict)
    assert any(call.args == ("X-DGPU-Run-ID", turn["id"]) for call in handler.send_header.call_args_list)
    assert any(call.args == ("X-DGPU-API-Version", app.API_VERSION)
               for call in handler.send_header.call_args_list)
    assert store.count_runs() == 0  # high-frequency autocomplete stays out of the synchronous metrics DB
    sampler.capture.assert_not_called()
    history.close()


def test_streamed_completions_archive_reassembled_output(gateway, monkeypatch, tmp_path):
    handler, _store, _sampler = gateway
    history = app.ChatHistoryStore(tmp_path / "autocomplete-stream.sqlite3", enabled=True)
    handler.server.app_state.chat.history = history
    wire = (
        b'data: {"choices":[{"text":"pri"}]}\n\n'
        b'data: {"choices":[{"text":"nt(1)","finish_reason":"stop"}],'
        b'"usage":{"prompt_tokens":5,"completion_tokens":3}}\n\n'
        b'data: [DONE]\n\n'
    )
    monkeypatch.setattr(app.urlrequest, "urlopen", Mock(return_value=io.BytesIO(wire)))

    handler._proxy_openai_completions(
        "/v1/r9700/autocomplete/completions", {"prompt": "def f():", "stream": True}
    )
    history.flush()

    turn = history.query(include_content=True)[0]
    assert turn["output_text"] == "print(1)"
    assert turn["input_tokens"] == 5 and turn["output_tokens"] == 3
    assert turn["finish_reason"] == "stop"
    history.close()


def test_infill_proxy_hits_infill_endpoint(gateway, monkeypatch):
    handler, store, _ = gateway
    backend = Mock(return_value=io.BytesIO(b'{"content":"x"}'))
    monkeypatch.setattr(app.urlrequest, "urlopen", backend)
    handler._proxy_openai_completions("/v1/r9700/autocomplete/infill",
                                      {"input_prefix": "a", "input_suffix": "b"}, infill=True)
    assert backend.call_args.args[0].full_url == "http://backend/infill"
    assert store.count_runs() == 0


def test_completions_stream_passthrough_emits_full_done_event(gateway, monkeypatch):
    handler, store, _ = gateway
    wire = b'data: {"choices":[{"text":"x"}]}\n\ndata: [DONE]\n\n'
    monkeypatch.setattr(app.urlrequest, "urlopen", Mock(return_value=io.BytesIO(wire)))
    handler._proxy_openai_completions("/v1/r9700/autocomplete/completions",
                                      {"prompt": "a", "stream": True})
    assert handler.wfile.getvalue() == wire  # full stream incl. [DONE]'s terminating blank line
    assert store.count_runs() == 0


def test_autocomplete_records_project_usage(gateway, monkeypatch, tmp_path):
    handler, store, _ = gateway
    ledger = app.UsageLedger(tmp_path / "u.sqlite3", enabled=True, flush_interval=100)
    handler.server.app_state.chat.usage = ledger
    body = json.dumps({"choices": [{"text": "x"}],
                       "usage": {"prompt_tokens": 12, "completion_tokens": 4}}).encode()
    monkeypatch.setattr(app.urlrequest, "urlopen", Mock(return_value=io.BytesIO(body)))
    handler._proxy_openai_completions("/v1/r9700/autocomplete/completions", {"prompt": "def f():"})
    rows = ledger.query()
    assert len(rows) == 1
    assert rows[0]["connection_type"] == "autocomplete"
    assert rows[0]["requests"] == 1
    assert rows[0]["input_tokens"] == 12 and rows[0]["output_tokens"] == 4
    ledger.close()


def test_gateway_chat_records_usage_under_self_tagged_connection_type(gateway, monkeypatch, tmp_path):
    handler, store, _ = gateway
    ledger = app.UsageLedger(tmp_path / "u.sqlite3", enabled=True, flush_interval=100)
    handler.server.app_state.chat.usage = ledger
    handler.headers = {"X-DGPU-Connection-Type": "training"}  # any pipeline can self-tag
    result = {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
              "usage": {"prompt_tokens": 7, "completion_tokens": 3}}
    monkeypatch.setattr(app.urlrequest, "urlopen", Mock(return_value=io.BytesIO(json.dumps(result).encode())))
    handler._proxy_openai_chat("/v1/r9700/developer/chat/completions",
                               {"messages": [{"role": "user", "content": "hi"}]})
    rows = ledger.query()
    assert any(r["connection_type"] == "training" and r["requests"] == 1
               and r["input_tokens"] == 7 and r["output_tokens"] == 3 for r in rows)
    ledger.close()


def _run_chat(handler, monkeypatch, headers):
    handler.headers = headers
    result = {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
              "usage": {"prompt_tokens": 5, "completion_tokens": 2}}
    monkeypatch.setattr(app.urlrequest, "urlopen", Mock(return_value=io.BytesIO(json.dumps(result).encode())))
    handler._proxy_openai_chat("/v1/r9700/developer/chat/completions", {"messages": []})


def test_unregistered_bearer_key_becomes_a_project_without_401(gateway, monkeypatch):
    handler, store, _ = gateway
    _run_chat(handler, monkeypatch, {"Authorization": "Bearer my-cool-repo"})  # not registered
    run = store.recent(1)[0]
    assert run["status"] == "completed"  # no 401 for an unknown key
    assert store.get_project(run["project_id"])["name"] == "my-cool-repo"  # auto-created


def test_project_header_auto_creates_and_attributes(gateway, monkeypatch):
    handler, store, _ = gateway
    _run_chat(handler, monkeypatch, {"X-DGPU-Project": "TeamAlpha"})
    assert store.get_project(store.recent(1)[0]["project_id"])["name"] == "TeamAlpha"


def test_anonymous_request_lands_in_the_default_project(gateway, monkeypatch):
    handler, store, _ = gateway
    _run_chat(handler, monkeypatch, {})  # nothing identifying -> watertight default
    assert store.get_project(store.recent(1)[0]["project_id"])["name"] == "unassigned"


def test_registered_client_id_still_resolves_to_its_project(gateway):
    handler, store, _ = gateway
    reg = store.register_client("RegisteredRepo", None, "/tmp/out.jsonl")
    handler.headers = {"Authorization": f"Bearer {reg['client_id']}"}
    project_id, client = handler._resolve_project()
    assert client["id"] == reg["client_id"]
    assert project_id == reg["project_id"]


def test_fully_cached_prompt_and_zero_completion_are_not_missing():
    payload = {"usage": {"prompt_tokens": 100, "completion_tokens": 0},
               "timings": {"prompt_n": 0, "cache_n": 100, "prompt_ms": 0, "predicted_n": 0}}
    usage = app.ChatService._normalize_usage(payload)
    timing = app.ChatService._normalize_timing(payload, usage, 2)
    assert usage["prefill_tokens"] == 0
    assert usage["cached_input_tokens"] == 100
    assert usage["output_tokens"] == 0
    assert timing["prefill_duration_ms"] == 0
    assert timing["backend_prompt_tokens"] == 0


def test_native_prompt_counts_include_cache_in_total():
    usage = app.ChatService._normalize_usage({"timings": {"prompt_n": 10, "cache_n": 90, "predicted_n": 5}})
    assert usage["input_tokens"] == 100
    assert usage["prefill_tokens"] == 10
    assert usage["total_tokens"] == 105


def test_prefill_latency_is_not_reported_as_decode_speed():
    usage = {"output_tokens": 100}
    timing = app.ChatService._normalize_timing({}, usage, 20)
    assert timing["tokens_per_second"] is None
    assert timing["end_to_end_tokens_per_second"] == 5
    timing = app.ChatService._normalize_timing({"timings": {"predicted_ms": 4000}}, usage, 20)
    assert timing["tokens_per_second"] == 25


def test_done_stops_reading_without_waiting_for_backend_eof(gateway, monkeypatch):
    handler, store, _ = gateway
    class PersistentStream(io.BytesIO):
        def readline(self, *args):
            assert self.tell() < len(self.getvalue()), "Gateway waited for EOF after [DONE]"
            return super().readline(*args)
    monkeypatch.setattr(app.urlrequest, "urlopen", Mock(return_value=PersistentStream(b"data: [DONE]\n\n")))
    handler._proxy_openai_chat("/v1/r9700/developer/chat/completions", {"stream": True, "messages": []})
    assert store.recent(1)[0]["status"] == "completed"


def test_truncated_stream_is_not_a_successful_completion(gateway, monkeypatch):
    handler, store, _ = gateway
    monkeypatch.setattr(app.urlrequest, "urlopen", Mock(return_value=io.BytesIO(
        b'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n')))
    handler._proxy_openai_chat("/v1/r9700/developer/chat/completions", {"stream": True, "messages": []})
    run = store.get(store.recent(1)[0]["id"])
    assert run["status"] == "failed"
    assert "truncated" in run["error_text"]


def test_reasoning_stream_tracks_span_without_counting_chunks_as_tokens(gateway, monkeypatch):
    handler, store, _ = gateway
    wire = (b'data: {"choices":[{"delta":{"reasoning_content":"thinking"}}]}\n\n'
            b'data: {"choices":[{"delta":{"content":"done"},"finish_reason":"stop"}],'
            b'"usage":{"completion_tokens":50}}\n\ndata: [DONE]\n\n')
    monkeypatch.setattr(app.urlrequest, "urlopen", Mock(return_value=io.BytesIO(wire)))
    handler._proxy_openai_chat("/v1/r9700/developer/chat/completions", {"stream": True, "messages": []})
    run = store.get(store.recent(1)[0]["id"])
    assert run["usage"]["thinking_tokens"] is None
    assert run["usage"]["thinking_characters"] == 8
    assert run["usage"]["thinking_tokens_estimated"] == 2  # len("thinking")/4
    assert run["usage"]["thinking_tokens_source"] == "estimated_from_characters"
    assert run["timing"]["reasoning_duration_ms"] is not None
    assert run["timing"]["time_to_first_visible_token_ms"] is not None
    assert run["reasoning_text"] is None
