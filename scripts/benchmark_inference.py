#!/usr/bin/env python3
"""Compare inference settings through the dual-GPU gateway and save validated profiles."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any
from urllib import error as urlerror
from urllib import request as urlrequest
from urllib.parse import quote, urlencode

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dual_gpu_setup.lan_access import gateway_request  # noqa: E402

PROMPTS = [
    ("short", "Explain in two sentences why the sky is blue.", 128),
    ("code", "Write a Python function that merges two sorted lists into one sorted list, with a docstring and two tests.", 384),
    ("long-prefill", ("The quick brown fox jumps over the lazy dog. " * 150) + "\nSummarise the text above in one sentence.", 96),
]
FORMAT = 2
HIGHER_IS_BETTER = ("prompt_tokens_per_s", "generation_tokens_per_s", "tokens_per_watt_hour")
SPEED_METRICS = ("prompt_tokens_per_s", "generation_tokens_per_s", "end_to_end_tokens_per_s")
SAMPLING = {"temperature": 0, "top_k": 1, "seed": 7, "cache_prompt": False, "stream": False}


def _post(url: str, body: dict[str, Any], timeout: float, lane: str | None) -> dict[str, Any]:
    headers = {"Content-Type": "application/json", "X-DGPU-No-History": "true"}
    if lane:
        headers["X-DGPU-Target"] = lane
    req = gateway_request(url, data=json.dumps(body).encode(), headers=headers)
    with urlrequest.urlopen(req, timeout=timeout) as response:  # noqa: S310 - the user's own service
        return json.load(response)


def _get(url: str, timeout: float = 30) -> Any:
    with urlrequest.urlopen(gateway_request(url), timeout=timeout) as response:  # noqa: S310
        return json.load(response)


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _load_suite(path: Path) -> dict[str, Any]:
    suite = json.loads(path.read_text("utf-8"))
    if not isinstance(suite, dict) or not isinstance(suite.get("id"), str) or not suite["id"].strip():
        raise ValueError("The suite needs a non-empty string id.")
    cases = suite.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("The suite needs at least one case.")
    if "reasoning_effort" in suite and not isinstance(suite["reasoning_effort"], str):
        raise ValueError("reasoning_effort must be a string.")
    names = set()
    for case in cases:
        if not isinstance(case, dict):
            raise ValueError("Each suite case must be an object.")
        name, prompt, limit = (case.get(key) for key in ("name", "prompt", "max_tokens"))
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ValueError("Each case needs a unique, non-empty name.")
        if not isinstance(prompt, str) or not prompt.strip() or type(limit) is not int or limit < 1:
            raise ValueError(f"{name} needs a prompt and a positive max_tokens integer.")
        if "expected_text" in case and (
            not isinstance(case["expected_text"], str) or not case["expected_text"].strip() or "expected_json" in case
        ):
            raise ValueError(f"{name} needs a non-empty expected_text or one expected_json value.")
        if "response_format" in case and not isinstance(case["response_format"], dict):
            raise ValueError(f"{name} response_format must be an object.")
        names.add(name)
    _canonical(suite)
    return suite


def _check_response(reply: dict[str, Any], case: dict[str, Any]) -> bool | None:
    if "expected_json" not in case and "expected_text" not in case:
        return None
    choices = reply.get("choices") or [{}]
    text = (choices[0].get("message") or {}).get("content")
    if not isinstance(text, str) or choices[0].get("finish_reason") != "stop":
        return False
    if "expected_text" in case:
        return text.strip() == case["expected_text"].strip()
    try:
        return _canonical(json.loads(text)) == _canonical(case["expected_json"])
    except ValueError:
        return False


def _read_run(url: str, reply: dict[str, Any], model: str, lane: str | None,
              expected_lanes: tuple[str, ...]) -> dict[str, Any]:
    run_id = reply.get("dgpu_run_id")
    record = _get(f"{url}/api/runs/{quote(run_id, safe='')}") if run_id else {}
    if lane and (record.get("target") != lane or record.get("lane_keys") != [lane]):
        raise ValueError(f"Requested lane {lane!r}, but run {run_id or '(missing ID)'} reported "
                         f"target {record.get('target')!r} and lanes {record.get('lane_keys')!r}.")
    if expected_lanes and set(record.get("lane_keys") or []) != set(expected_lanes):
        raise ValueError(f"Expected lanes {', '.join(expected_lanes)}, but run {run_id or '(missing ID)'} "
                         f"reported {record.get('lane_keys')!r}.")
    if record:
        model_path = (record.get("model_path") or "").replace("\\", "/")
        matches_catalog_id = model.startswith("lmstudio:") and model_path.endswith("/" + model.removeprefix("lmstudio:"))
        if model not in (record.get("model_name"), f"dgpu:{record.get('target')}") and not matches_catalog_id:
            raise ValueError(f"Requested model {model!r}, but run {run_id} served {record.get('model_name')!r}.")
    return record


def _server_identity(record: dict[str, Any]) -> dict[str, Any] | None:
    if not record:
        return None
    config = record.get("configuration") or {}
    identity = {key: record.get(key) for key in (
        "target", "model_name", "model_fingerprint", "lane_keys", "context_window", "device", "host_os",
    )}
    model_path = record.get("model_path") or ""
    identity.update(model_file=model_path.replace("\\", "/").rsplit("/", 1)[-1] or None,
                    runtime=config.get("runtime"), inference_settings=config.get("inference_settings"),
                    gpu_config=[{key: lane.get(key) for key in ("key", "match", "display", "pci_bus", "vram_gb", "backend")}
                                for lane in config.get("lanes", [])],
                    reasoning={key: val for key, val in (config.get("reasoning") or {}).items()
                               if key != "output_limit_tokens"})
    return identity


def _medians(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary = {}
    for key in (*SPEED_METRICS, "seconds"):
        values = [r[key] for r in rows if r.get(key) is not None]
        summary[key] = statistics.median(values) if values else None
    summary["quality_passes"] = sum(r["quality_passed"] is True for r in rows)
    summary["quality_checked"] = sum(r["quality_passed"] is not None for r in rows)
    draft_rows = [r for r in rows if r.get("draft_tokens") and r.get("draft_accepted_tokens") is not None]
    if draft_rows:
        drafted = sum(r["draft_tokens"] for r in draft_rows)
        accepted = sum(r["draft_accepted_tokens"] for r in draft_rows)
        summary.update(draft_tokens=drafted, draft_accepted_tokens=accepted, draft_acceptance_rate=accepted / drafted)
    return summary


def _hardware(url: str, lanes: list[str], started: float, finished: float, os_name: str | None) -> dict[str, Any]:
    try:
        params = {"start": started, "end": finished}
        if len(lanes) == 1:
            params["lane"] = lanes[0]
        if os_name:
            params["os"] = os_name
        query = urlencode(params)
        payload = _get(f"{url}/api/hardware/summary?{query}")
        return {"gpus": {bus: gpu for bus, gpu in payload.get("gpus", {}).items() if gpu.get("lane", bus) in lanes},
                "host": payload.get("host")}
    except (OSError, ValueError) as exc:
        return {"error": f"hardware log unavailable: {exc}"}


def _commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5,
                              cwd=Path(__file__).resolve().parent.parent).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def run_benchmark(url: str, model: str, lane: str | None, reps: int = 3, timeout: float = 600.0,
                  prompts=PROMPTS, *, suite: dict[str, Any] | None = None, warmups: int = 1,
                  expected_lanes: tuple[str, ...] = ()) -> dict[str, Any]:
    if reps < 1 or warmups < 0:
        raise ValueError("Use at least one repetition and zero or more warmups.")
    url = url.rstrip("/")
    if suite is None:
        suite = {"id": "standard", "cases": [{"name": name, "prompt": prompt, "max_tokens": limit}
                                             for name, prompt, limit in prompts]}
    cases = suite["cases"]
    options = {**SAMPLING}
    if "reasoning_effort" in suite:
        options["reasoning_effort"] = suite["reasoning_effort"]

    def request_case(case: dict[str, Any]) -> tuple[dict[str, Any], float, dict[str, Any]]:
        body = {"model": model, "messages": [{"role": "user", "content": case["prompt"]}],
                "max_tokens": case["max_tokens"], **options}
        if "response_format" in case:
            body["response_format"] = case["response_format"]
        t0 = time.perf_counter()
        reply = _post(f"{url}/v1/chat/completions", body, timeout, lane)
        elapsed = time.perf_counter() - t0
        return reply, elapsed, _read_run(url, reply, model, lane, expected_lanes)

    for _ in range(warmups):
        request_case(cases[0])
    started, rows, servers = time.time(), [], []
    for case in cases:
        for rep in range(reps):
            reply, elapsed, record = request_case(case)
            identity = _server_identity(record)
            if identity and identity not in servers:
                servers.append(identity)
            usage, timings = reply.get("usage") or {}, reply.get("timings") or {}
            generated = usage.get("completion_tokens")
            if generated is None:
                generated = timings.get("predicted_n")
            timing = record.get("timing") or {}
            rows.append({
                "prompt": case["name"], "rep": rep, "seconds": elapsed, "completion_tokens": generated,
                "prompt_tokens": usage.get("prompt_tokens"), "prompt_evaluated_tokens": timings.get("prompt_n"),
                "prompt_cached_tokens": timings.get("cache_n"), "prompt_tokens_per_s": timings.get("prompt_per_second"),
                "generation_tokens_per_s": timings.get("predicted_per_second"),
                "end_to_end_tokens_per_s": generated / elapsed if generated is not None and elapsed else None,
                "draft_tokens": timing.get("draft_tokens"),
                "draft_accepted_tokens": timing.get("draft_accepted_tokens"),
                "concurrent_requests_at_start": timing.get("concurrent_requests_at_start"),
                "run_id": reply.get("dgpu_run_id"), "quality_passed": _check_response(reply, case),
            })
    finished = time.time()
    summary = _medians(rows)
    lanes = (servers[0].get("lane_keys") or []) if len(servers) == 1 else []
    serving_os = (servers[0].get("host_os") or {}).get("system") if len(servers) == 1 else None
    hardware = _hardware(url, lanes, started, finished, serving_os) if lanes else {}
    gpus = hardware.get("gpus", {})
    energy = [g.get("energy_wh") for g in gpus.values()]
    measured_lanes = {gpu.get("lane", bus) for bus, gpu in gpus.items() if gpu.get("energy_wh") is not None}
    if measured_lanes == set(lanes) and energy and all(value is not None for value in energy) and sum(energy) > 0:
        if all(r["completion_tokens"] is not None for r in rows):
            summary["tokens_per_watt_hour"] = sum(r["completion_tokens"] for r in rows) / sum(energy)
            summary["energy_wh"] = sum(energy)
    junction = [g.get("temp_junction_c", {}).get("max") for g in gpus.values()]
    summary["peak_junction_c"] = max((value for value in junction if value is not None), default=None)
    return {
        "format": FORMAT, "started_at": started, "finished_at": finished, "host_os": serving_os or platform.system(),
        "machine": platform.node(), "git_commit": _commit(), "model": model, "lane": lane, "reps": reps,
        "expected_lanes": list(expected_lanes), "warmups": warmups, "request_options": options, "suite_id": suite["id"],
        "suite_fingerprint": hashlib.sha256(_canonical(suite).encode()).hexdigest(),
        "servers": servers, "summary": summary, "hardware": hardware, "samples": rows,
        "cases": {case["name"]: _medians([r for r in rows if r["prompt"] == case["name"]]) for case in cases},
    }


def _fingerprints(report: dict[str, Any]) -> list[str]:
    servers = report.get("servers", [])
    if len(servers) != 1:
        return []
    settings = servers[0].get("inference_settings") or {}
    values = settings.get("model_fingerprints") or [servers[0].get("model_fingerprint")]
    return values if all(values) else []


def compare(baseline: dict[str, Any], candidate: dict[str, Any], tolerance: float = 0.03) -> dict[str, Any]:
    if not 0 <= tolerance < 1:
        raise ValueError("Tolerance must be in [0, 1).")
    problems, rows = [], []
    modern = baseline.get("format") == candidate.get("format") == FORMAT
    keys = ["host_os"]
    left_files, right_files = _fingerprints(baseline), _fingerprints(candidate)
    if not (modern and left_files and right_files):
        keys.append("model")
    elif left_files != right_files:
        problems.append("The model GGUF fingerprints differ.")
    if modern:
        keys.extend(("suite_id", "suite_fingerprint", "request_options", "warmups", "reps"))
        for label, report in (("Baseline", baseline), ("Candidate", candidate)):
            if len(report.get("servers", [])) != 1 or not all(row.get("run_id") for row in report["samples"]):
                problems.append(f"{label} needs one verified serving deployment across all samples.")
    elif baseline.get("format") != candidate.get("format"):
        problems.append("Benchmark report formats differ. Record a new baseline to compare native decode speeds.")
    for key in keys:
        if baseline.get(key) != candidate.get(key):
            problems.append(f"{key} differs: baseline {baseline.get(key)!r} vs candidate {candidate.get(key)!r}")

    def metrics(b: dict[str, Any], c: dict[str, Any], names: tuple[str, ...], case: str | None = None) -> None:
        for key in names:
            left, right = b.get(key), c.get(key)
            row = {"metric": key, "baseline": left, "candidate": right, "verdict": "not measured"}
            if case is not None:
                row["case"] = case
            if left is not None and right is not None and left > 0:
                change = (right - left) / left if key != "seconds" else (left - right) / left
                row.update(change_pct=round(change * 100, 2), verdict="regression" if change < -tolerance else "ok")
                if change < -tolerance:
                    prefix = f"{case}: " if case else ""
                    problems.append(f"{prefix}{key} {'rose' if key == 'seconds' else 'fell'} {abs(change) * 100:.1f}% "
                                    f"(baseline {left:.2f}, candidate {right:.2f})")
            elif case is not None and left is not None and right is None:
                problems.append(f"{case}: candidate is missing {key}.")
            rows.append(row)

    if baseline.get("format") == candidate.get("format"):
        metrics(baseline["summary"], candidate["summary"], HIGHER_IS_BETTER)
    if modern:
        if set(baseline["cases"]) != set(candidate["cases"]):
            problems.append("The reports contain different workload cases.")
        for name, left in baseline["cases"].items():
            if name in candidate["cases"]:
                metrics(left, candidate["cases"][name], (*SPEED_METRICS, "seconds"), case=name)
        for label, report in (("Baseline", baseline), ("Candidate", candidate)):
            summary = report["summary"]
            if summary["quality_passes"] < summary["quality_checked"]:
                problems.append(f"{label} failed one or more output checks.")
    return {"ok": not problems, "tolerance": tolerance, "metrics": rows, "problems": problems}


def save_profile(baseline: dict[str, Any], candidate: dict[str, Any], name: str,
                 tolerance: float = 0.03) -> dict[str, Any]:
    verdict = compare(baseline, candidate, tolerance)
    problems = list(verdict["problems"])
    for label, report in (("Baseline", baseline), ("Candidate", candidate)):
        samples, servers = report.get("samples", []), report.get("servers", [])
        if report.get("format") != FORMAT:
            problems.append(f"{label} needs a format {FORMAT} report.")
            continue
        if not samples or any(row["quality_passed"] is not True for row in samples):
            problems.append(f"{label} needs a passing output check for every sample.")
        if not samples or any(row["concurrent_requests_at_start"] != 1 for row in samples):
            problems.append(f"{label} needs isolated requests with verified concurrency of one at request start.")
        settings = servers[0].get("inference_settings") if len(servers) == 1 else None
        runtime = (servers[0].get("runtime") or {}) if len(servers) == 1 else {}
        if (not settings or not settings.get("launch_options") or not _fingerprints(report)
                or not all(settings.get("draft_fingerprints", []))
                or not any(runtime.get(key) for key in ("build", "version", "commit"))
                or not all(row.get("run_id") for row in samples)
                or not servers[0].get("lane_keys")):
            problems.append(f"{label} needs one verified deployment with recorded model, lanes, runtime and tuning settings.")
        if any(not row.get("generation_tokens_per_s") for row in samples):
            problems.append(f"{label} needs native decode timings for every sample.")
    if not any(metric["metric"] in (*SPEED_METRICS, "seconds") and metric.get("change_pct", 0) > tolerance * 100
               for metric in verdict["metrics"]):
        problems.append("The candidate needs a measured speed or latency improvement greater than the tolerance.")
    if problems:
        raise ValueError(" ".join(problems))
    return {
        "format": 1, "name": name, "model": candidate["model"], "suite_id": candidate["suite_id"],
        "suite_fingerprint": candidate["suite_fingerprint"], "request_options": candidate["request_options"],
        "host_os": candidate["host_os"], "serving_concurrency_at_start": 1, "deployment": candidate["servers"][0],
        "baseline_deployment": baseline["servers"][0], "comparison": verdict, "cases": candidate["cases"],
        "baseline_run_ids": [row["run_id"] for row in baseline["samples"]],
        "candidate_run_ids": [row["run_id"] for row in candidate["samples"]],
    }


def _filename_component(value: str) -> str:
    return re.sub(r"[^\w.-]+", "_", value).strip(".") or "benchmark"


def _write_report(path: Path, report: dict[str, Any]) -> None:
    data = json.dumps(report, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        handle.write(data)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--url", default="http://127.0.0.1:8090")
    run.add_argument("--model", required=True)
    placement = run.add_mutually_exclusive_group()
    placement.add_argument("--lane", help="Route requests to one GPU and verify that it served them.")
    placement.add_argument("--expect-lanes", help="Verify comma-separated lanes of an already deployed split model.")
    run.add_argument("--reps", type=int, default=3)
    run.add_argument("--warmups", type=int, default=1)
    run.add_argument("--timeout", type=float, default=600)
    run.add_argument("--suite", type=Path, help="JSON workload suite with optional expected_text or expected_json per case.")
    run.add_argument("--out", type=Path, default=Path("baselines"))
    run.add_argument("--label", default="")
    cmp_ = sub.add_parser("compare")
    profile = sub.add_parser("save-profile", help="Save a faster, verified and quality-checked deployment for this workload.")
    for cmd in (cmp_, profile):
        cmd.add_argument("--baseline", type=Path, required=True)
        cmd.add_argument("--candidate", type=Path, required=True)
        cmd.add_argument("--tolerance", type=float, default=0.03)
    profile.add_argument("--name", required=True)
    profile.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "run":
            if not math.isfinite(args.timeout) or args.timeout <= 0:
                raise ValueError("Timeout must be positive and finite.")
            suite = _load_suite(args.suite) if args.suite else None
            expected_lanes = tuple(lane.strip() for lane in args.expect_lanes.split(",")) if args.expect_lanes else ()
            if expected_lanes and (not all(expected_lanes) or len(set(expected_lanes)) < 2):
                raise ValueError("--expect-lanes needs at least two distinct GPU lane keys.")
            result = run_benchmark(args.url, args.model, args.lane, args.reps, args.timeout,
                                   suite=suite, warmups=args.warmups, expected_lanes=expected_lanes)
            label = _filename_component(args.label or time.strftime("%Y%m%dT%H%M%S"))
            name = f"{_filename_component(result['host_os'].lower())}-{label}-{_filename_component(args.model)}.json"
            path = args.out / name
            _write_report(path, result)
            print(json.dumps(result["summary"], indent=2))
            print(f"wrote {path}")
            return int(result["summary"]["quality_passes"] < result["summary"]["quality_checked"])
        baseline = json.loads(args.baseline.read_text("utf-8"))
        candidate = json.loads(args.candidate.read_text("utf-8"))
        if args.command == "save-profile":
            _write_report(args.out, save_profile(baseline, candidate, args.name, args.tolerance))
            print(f"wrote {args.out}")
            return 0
        verdict = compare(baseline, candidate, args.tolerance)
        print(json.dumps(verdict, indent=2))
        return 0 if verdict["ok"] else 1
    except urlerror.HTTPError as exc:
        print(f"Gateway HTTP {exc.code}: {exc.read(1024).decode(errors='replace')}", file=sys.stderr)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"Benchmark failed: {exc}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
