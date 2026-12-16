"""Managed agent jobs through the HTTP API using isolated stores and local-model stubs."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

import app
from dual_gpu_setup.agent_jobs import AgentJobs


SCENE = {"name": "Pavilion", "parts": [
    {"shape": "box", "position": [0, 0.5, 0], "size": [4, 1, 3], "color": "#663322"},
    {"shape": "cylinder", "position": [0, 2, 0], "size": [1, 2, 1], "color": "#e9b888"},
]}
REQUEST = {"task": "Build a pavilion", "skill": "threejs-asset", "model": "builder", "lane": "r9700"}
REVIEWER = {"model": "reviewer", "lane": "9070xt"}


def response(data):
    return {"choices": [{"message": {"content": json.dumps(data)}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 103, "completion_tokens": 70, "total_tokens": 173}}


@pytest.fixture
def pilot(live_app):
    live = live_app(project_toml="agent_jobs_enabled = true")
    for lane in live.state.config.lanes:
        model = "builder" if lane.key == "r9700" else "reviewer"
        process = SimpleNamespace(ctx_size=8192, base_url=f"http://127.0.0.1:{lane.port}", stop=lambda: None)
        live.state.manager.handles[lane.key] = app.ServerHandle(lane.key, app.ModelConfig(model, f"{model}.gguf"),
                                                              [lane], process)
    return live


def await_job(live, job_id):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        status, job = live.get(f"/api/agent-jobs/{job_id}")
        assert status == 200
        if job["status"] not in {"running", "cancel_requested"}:
            return job
        time.sleep(0.02)
    pytest.fail("Agent job never reached terminal status")


def test_feature_is_opt_in_and_rejects_nonlocal_host(live_app):
    live = live_app()
    assert live.get("/api/harnesses/studio")[1]["managed_execution"] is False
    assert live.get("/api/harnesses/opencode")[1]["external_connection"] is True
    assert live.post("/api/agent-jobs", REQUEST)[0] == 503
    assert not (live.state.data_dir / "agent_jobs.sqlite3").exists()
    bad_host = Request(live.base + "/api/skills", headers={"Host": "remote.example"})
    with pytest.raises(HTTPError) as error:
        urlopen(bad_host, timeout=3)
    assert error.value.code == 403


def test_builder_reviewer_outputs_and_idempotency(pilot, monkeypatch):
    calls = []
    review = {"verdict": "pass", "notes": ["Matches the pavilion brief."]}

    def post_model(url, payload, timeout):
        calls.append(payload["model"])
        assert payload["response_format"] == {"type": "json_object"}
        assert url.startswith("http://127.0.0.1:") and timeout > 0
        if payload["model"] == "builder":
            assert "recognizable asset" in payload["messages"][0]["content"]
            return response(SCENE)
        assert json.loads(payload["messages"][1]["content"])["scene"] == SCENE
        return response(review)

    monkeypatch.setattr(pilot.state.chat, "_post_json", post_model)
    assert pilot.get("/api/skills")[1]["skills"][0]["id"] == REQUEST["skill"]
    models = pilot.get("/api/model-harness-compatibility")[1]["loaded_models"]
    assert {model["lane"]: model["model"] for model in models} == {"r9700": "builder", "9070xt": "reviewer"}
    assert all(model["reasoning_efforts"] == ["default"] for model in models)
    payload = {**REQUEST, "reviewer": REVIEWER, "context_window": 8192, "max_dimensions": [4, 3, 3],
               "idempotency_key": "pavilion-v1"}
    status, started = pilot.post("/api/agent-jobs", payload)
    assert status == 202
    job = await_job(pilot, started["id"])
    assert job["status"] == "completed", job
    assert job["result"]["review"] == review
    assert job["result"]["builder"]["usage"]["input_tokens"] == 103
    assert job["result"]["geometry"]["dimensions"] == [4, 3, 3]
    artifact_status, artifact = pilot.get(job["result"]["artifact_url"])
    assert artifact_status == 200
    assert b"export function createAsset(THREE)" in artifact["raw"]
    assert pilot.post("/api/agent-jobs", payload)[1]["id"] == job["id"]
    assert pilot.post("/api/agent-jobs", {**payload, "task": "Build a bench"})[0] == 409
    assert calls == ["builder", "reviewer"]
    assert pilot.state.store.recent(20) == []


def test_fails_closed_for_local_model_mismatch_and_unvalidated_geometry(pilot, monkeypatch):
    monkeypatch.setattr(pilot.state.chat, "_post_json", lambda *_args: response(SCENE))
    assert pilot.post("/api/agent-jobs", {**REQUEST, "model": "another"})[0] == 409
    assert pilot.post("/api/agent-jobs", {**REQUEST, "context_window": 4096})[0] == 409
    assert pilot.post("/api/agent-jobs", {**REQUEST, "harness": "opencode"})[0] == 400
    assert pilot.post("/api/agent-jobs", {**REQUEST, "local_only": False})[0] == 400
    assert pilot.post("/api/agent-jobs", {**REQUEST, "reviewer": {"model": "builder", "lane": "r9700"}})[0] == 400
    status, started = pilot.post("/api/agent-jobs", {**REQUEST, "max_dimensions": [2, 2, 2]})
    assert status == 202
    job = await_job(pilot, started["id"])
    assert job["status"] == "failed"
    assert "maximum dimensions" in job["error"]
    assert pilot.get(f"/api/agent-jobs/{job['id']}/artifact")[0] == 404


def test_busy_reviewer_keeps_valid_asset_and_never_sends_review(pilot, monkeypatch):
    def post_model(_url, payload, _timeout):
        assert payload["model"] == "builder"
        return response(SCENE)

    monkeypatch.setattr(pilot.state.chat, "_post_json", post_model)
    with pilot.state.manager.handles["9070xt"].serving():
        status, started = pilot.post("/api/agent-jobs", {**REQUEST, "reviewer": REVIEWER})
        assert status == 202
        job = await_job(pilot, started["id"])
    assert job["status"] == "failed"
    assert "9070xt is serving another request" in job["error"]
    assert pilot.get(job["result"]["artifact_url"])[0] == 200


def test_cancel_after_builder_preserves_asset_and_skips_reviewer(pilot, monkeypatch):
    waiting = threading.Event()
    finish = threading.Event()

    def post_model(_url, payload, _timeout):
        assert payload["model"] == "builder"
        waiting.set()
        assert finish.wait(5)
        return response(SCENE)

    monkeypatch.setattr(pilot.state.chat, "_post_json", post_model)
    status, started = pilot.post("/api/agent-jobs", {**REQUEST, "reviewer": REVIEWER})
    assert status == 202
    try:
        assert waiting.wait(3)
        assert pilot.post(f"/api/agent-jobs/{started['id']}/cancel")[1]["status"] == "cancel_requested"
    finally:
        finish.set()
    job = await_job(pilot, started["id"])
    assert job["status"] == "cancelled"
    assert pilot.get(job["result"]["artifact_url"])[0] == 200


def test_interrupted_job_retains_result_and_history(tmp_path):
    path = tmp_path / "agent_jobs.sqlite3"
    AgentJobs(path, None, None)
    job_id = "0" * 32
    db = sqlite3.connect(path)
    try:
        db.execute("INSERT INTO jobs (id, request, status, created_at, updated_at, result) VALUES (?, ?, ?, ?, ?, ?)",
                   (job_id, "{}", "running", "now", "now", '{"module":"persisted asset"}'))
        db.commit()
    finally:
        db.close()
    restarted = AgentJobs(path, None, None)
    assert restarted.get(job_id)["status"] == "interrupted"
    assert restarted.artifact(job_id) == "persisted asset"


def test_dashboard_benchmark_grades_and_persists_a_threejs_case(pilot, monkeypatch):
    from contextlib import contextmanager
    from types import SimpleNamespace

    import dual_gpu_setup.harness_benchmark as benchmarks

    @contextmanager
    def complete(url, body, timeout):
        assert url == "http://127.0.0.1:8081"
        assert body["response_format"] == {"type": "json_object"} and timeout > 0
        gold = pilot.state.harness_benchmarks.key["three-04"]
        yield SimpleNamespace(read=lambda: json.dumps(response(gold)).encode("utf-8"))

    monkeypatch.setattr(benchmarks, "local_model_request", complete)
    monkeypatch.setattr(benchmarks, "docker_ready", lambda *_: False)
    catalog = pilot.get("/api/harness-benchmarks")[1]
    assert len(catalog["cases"]) == 30 and not catalog["code_grader_ready"]
    payload = {"case": "three-04", "harness": "studio", "model": "builder", "lane": "r9700"}
    assert pilot.post("/api/harness-benchmarks", {**payload, "case": "agent-01"})[0] == 400
    assert pilot.post("/api/harness-benchmarks", {**payload, "case": "code-04", "harness": "direct-api-baseline"})[0] == 503
    status, started = pilot.post("/api/harness-benchmarks", payload)
    assert status == 202
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        job = pilot.get(f"/api/harness-benchmarks/{started['id']}")[1]
        if job["status"] != "running":
            break
        time.sleep(0.02)
    assert job["status"] == "completed", job
    assert job["result"]["grade"]["passed"] is True
    assert pilot.get("/api/harness-benchmarks")[1]["runs"][0]["id"] == started["id"]
    assert pilot.get("/static/agent-panels.js")[0] == 200
    assert pilot.get("/static/three/three.module.min.js")[0] == 200
    assert pilot.get("/static/three/anything-else.js")[0] == 404
