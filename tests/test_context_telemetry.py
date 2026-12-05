from types import SimpleNamespace

import pytest

import app
from dual_gpu_setup.context_telemetry import ContextTelemetry, context_budget


def test_context_budget_does_not_double_count_the_cached_prefix():
    result = context_budget(100, 86, 80, 20, (70, 85, 95))
    assert result["utilization_pct"] == 86
    assert result["pressure_threshold"] == 85
    assert result["free_tokens"] == 14
    assert result["free_after_reserve"] == 0
    assert result["reserve_shortfall"] == 6
    assert context_budget(100, None, 3, 20, ())["free_after_reserve"] is None


def test_background_attribution_reconciles_model_counts_and_retains_only_counts(tmp_path, monkeypatch):
    telemetry = ContextTelemetry(tmp_path / "context.sqlite3", enabled=True, thresholds=(70, 85, 95), retention_days=30)
    worker = SimpleNamespace()
    monkeypatch.setattr(telemetry.adapter, "slots", lambda _: [
        {"id": 1, "capacity_tokens": 80, "kv_used_tokens": 20},
    ])
    monkeypatch.setattr(telemetry.adapter, "count", lambda *args: 8)
    secret = "confidential tool result " * 60
    payload = {"messages": [
        {"role": "system", "content": "Base instructions"},
        {"role": "tool", "content": secret},
        {"role": "user", "content": [{"type": "image_url", "image_url": "private image"}]},
        {"role": "tool", "content": secret},
    ], "tools": [{"type": "function"}], "max_completion_tokens": 24}
    identity = dict(run_id="test", configured_context=16384, session_id="one", project_id="proj",
                    origin_os="Windows", instance_id="split", slot_id=1, lane_keys=["r9700", "9070xt"])
    try:
        telemetry.enqueue(identity, worker, payload, {"message_sources": {"0": "skills"}, "mcp_tool_indices": [0]},
                          {"usage": {"input_tokens": 63, "cached_input_tokens": 40, "output_tokens": 8, "thinking_tokens": 4}})
        telemetry.pending.join()
        item, = telemetry.query(project_id="proj", session_id="one", origin_os="Windows")
        assert item["capacity_tokens"] == 80
        assert item["pressure_threshold"] == 70
        assert item["duplicate_parts"] == 1
        assert item["reasoning_tokens"] == 4
        assert item["kv_used_tokens"] == 20
        assert sum(part["tokens"] or 0 for part in item["categories"]) == 63
        categories = {part["category"]: part for part in item["categories"]}
        assert categories["skills"]["source"] == "attributed"
        assert categories["mcp_tools"]["tokens"] == 8
        assert categories["multimodal"]["tokens"] is None
        assert telemetry.query(origin_os="Linux") == []
        assert b"confidential" not in telemetry.path.read_bytes()
    finally:
        telemetry.close()


@pytest.mark.parametrize("split", [False, True])
def test_live_api_groups_windows_by_model_instance(live_app, monkeypatch, split):
    live = live_app()
    manager = live.state.manager
    lanes = manager.config.lanes

    def handle(key, assigned):
        process = SimpleNamespace(base_url=f"http://127.0.0.1:{assigned[0].port}", ctx_size=8192,
                                  stop=lambda: None, proc=None)
        return app.ServerHandle(key, app.ModelConfig(f"model-{key}", "x.gguf"), assigned, process)

    if split:
        manager.handles = {"primary": handle("primary", lanes)}
    else:
        manager.handles = {lane.key: handle(lane.key, [lane]) for lane in lanes}
    monkeypatch.setattr(live.state.context.adapter, "slots", lambda process: [
        {"id": 0, "capacity_tokens": 8192, "processing": False},
    ])
    status, response = live.get("/api/context")
    assert status == 200 and response["enabled"]
    assert len(response["instances"]) == (1 if split else 2)
    assert sum(len(item["lane_keys"]) for item in response["instances"]) == 2
    assert all(item["slots"][0]["capacity_tokens"] == 8192 for item in response["instances"])
    assert live.get("/api/context?limit=bad")[0] == 400
