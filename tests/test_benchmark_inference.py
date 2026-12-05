import copy
import json

import pytest

from dual_gpu_setup.server import _benchmark_settings
from scripts import benchmark_inference as bench


def test_benchmark_separates_decode_and_verifies_split_route(monkeypatch):
    requests = []
    record = {"target": "primary", "lane_keys": ["r9700", "9070xt"], "model_name": "qwen"}

    def post(url, body, timeout, lane):
        requests.append(lane)
        return {"dgpu_run_id": "id", "usage": {"completion_tokens": 12}}

    def get(url):
        if url.endswith("/api/runs/id"):
            return record
        assert "&lane=" not in url
        return {"gpus": {"0000:03:00.0": {"lane": "r9700", "energy_wh": 1},
                         "0000:04:00.0": {"lane": "9070xt", "energy_wh": 2},
                         "0000:05:00.0": {"lane": "other", "energy_wh": 9}}}

    monkeypatch.setattr(bench, "_post", post)
    monkeypatch.setattr(bench, "_get", get)
    result = bench.run_benchmark("http://gateway/", "qwen", None, reps=1, prompts=bench.PROMPTS[:1],
                                 expected_lanes=("r9700", "9070xt"))
    assert requests == [None, None]
    assert result["summary"]["generation_tokens_per_s"] is None
    assert "draft_acceptance_rate" not in result["summary"]
    assert result["summary"]["end_to_end_tokens_per_s"] > 0
    assert result["summary"]["tokens_per_watt_hour"] == 4
    assert result["servers"][0]["lane_keys"] == ["r9700", "9070xt"]
    with pytest.raises(ValueError, match="Requested lane 'r9700'"):
        bench.run_benchmark("http://gateway", "qwen", "r9700", reps=1, warmups=0)
    record.update(target="r9700", lane_keys=["r9700"])
    with pytest.raises(ValueError, match="Expected lanes r9700, 9070xt"):
        bench.run_benchmark("http://gateway", "qwen", None, reps=1, warmups=0, expected_lanes=("r9700", "9070xt"))
    with pytest.raises(ValueError, match="Requested model 'unknown'"):
        bench.run_benchmark("http://gateway", "unknown", "r9700", reps=1, warmups=0)


def test_profile_keeps_workload_and_settings_and_rejects_regressions(monkeypatch, tmp_path):
    deployment = {}

    def post(url, body, timeout, lane):
        return {"dgpu_run_id": deployment["id"], "usage": {"completion_tokens": 12},
                "timings": {"predicted_per_second": deployment["speed"]},
                "choices": [{"finish_reason": deployment.get("finish_reason", "stop"),
                             "message": {"content": deployment.get("output", '{"x":1}')}}]}

    def get(url):
        if "/api/hardware" in url:
            return {}
        return {"target": "r9700", "lane_keys": ["r9700"], "model_name": deployment["alias"],
                "context_window": 8192, "timing": {"concurrent_requests_at_start": 1, "draft_tokens": 6, "draft_accepted_tokens": 5},
                "configuration": {"runtime": {"commit": "actual-runtime"},
                                  "inference_settings": {"model_fingerprints": ["weights"], "launch_options": deployment["args"]}}}

    # Deterministic request timing while exercising the real report builder.
    ticks = iter((0, 2, 5, 6, 10, 11))
    monkeypatch.setattr(bench.time, "perf_counter", lambda: next(ticks))
    monkeypatch.setattr(bench, "_post", post)
    monkeypatch.setattr(bench, "_get", get)
    suite = {"id": "geometry", "cases": [{"name": "post", "prompt": "Give x.", "max_tokens": 30, "expected_json": {"x": 1}}]}
    deployment.update(id="plain-id", alias="plain", speed=30, args=["--parallel", "1"])
    baseline = bench.run_benchmark("http://gateway", "plain", "r9700", reps=1, warmups=0, suite=suite)
    deployment.update(id="mtp-id", alias="mtp", speed=45, args=["--spec-type", "draft-mtp"])
    candidate = bench.run_benchmark("http://gateway", "mtp", "r9700", reps=1, warmups=0, suite=suite)
    assert candidate["summary"]["draft_acceptance_rate"] == pytest.approx(5 / 6)
    assert bench.compare(baseline, candidate)["ok"]
    for name, report in (("plain", baseline), ("mtp", candidate)):
        (tmp_path / f"{name}.json").write_text(json.dumps(report), encoding="utf-8")
    profile_path = tmp_path / "saved-profile.json"
    assert bench.main(["save-profile", "--baseline", str(tmp_path / "plain.json"),
                       "--candidate", str(tmp_path / "mtp.json"), "--name", "pavilion", "--out", str(profile_path)]) == 0
    profile = json.loads(profile_path.read_text("utf-8"))
    assert profile["deployment"]["inference_settings"]["launch_options"] == ["--spec-type", "draft-mtp"]
    assert profile["candidate_run_ids"] == ["mtp-id"]
    assert profile["suite_id"] == "geometry"

    deployment.update(finish_reason="length")
    truncated = bench.run_benchmark("http://gateway", "mtp", "r9700", reps=1, warmups=0, suite=suite)
    with pytest.raises(ValueError, match="Candidate failed one or more output checks"):
        bench.save_profile(baseline, truncated, "pavilion")

    slow_case = copy.deepcopy(candidate)
    slow_case["cases"]["post"]["generation_tokens_per_s"] = 25
    assert "post: generation_tokens_per_s fell" in str(bench.compare(baseline, slow_case)["problems"])
    other_model = copy.deepcopy(candidate)
    other_model["servers"][0]["inference_settings"]["model_fingerprints"] = ["other-weights"]
    assert "The model GGUF fingerprints differ." in bench.compare(baseline, other_model)["problems"]
    concurrent = copy.deepcopy(candidate)
    concurrent["samples"][0]["concurrent_requests_at_start"] = 2
    with pytest.raises(ValueError, match="isolated requests"):
        bench.save_profile(baseline, concurrent, "pavilion")
    legacy = {"format": 1, "host_os": baseline["host_os"], "model": "plain", "summary": {}}
    assert "Benchmark report formats differ" in str(bench.compare(legacy, baseline)["problems"])


def test_launch_metadata_records_every_shard_and_excludes_unrelated_flags(tmp_path):
    first = tmp_path / "qwen-00001-of-00002.gguf"
    second = tmp_path / "qwen-00002-of-00002.gguf"
    first.write_bytes(b"first")
    second.write_bytes(b"second")
    args = ["llama-server", "--model", str(first), "--api-key", "private",
            "--cache-type-k=q8_0", "--spec-type", "draft-mtp", "--no-mmproj"]
    settings = _benchmark_settings(args, "rocm", first)
    assert settings["launch_options"] == ["--cache-type-k", "q8_0", "--spec-type", "draft-mtp", "--no-mmproj"]
    assert "private" not in json.dumps(settings)
    assert len(settings["model_fingerprints"]) == 2 and all(settings["model_fingerprints"])
    second.write_bytes(b"replaced second")
    updated = _benchmark_settings(args, "rocm", first)
    assert settings["model_fingerprints"][0] == updated["model_fingerprints"][0]
    assert settings["model_fingerprints"][1] != updated["model_fingerprints"][1]
