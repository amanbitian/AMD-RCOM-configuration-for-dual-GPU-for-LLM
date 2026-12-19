"""Run the same isolated combat prompt through Studio on each selected configuration."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import time
from urllib import error, request


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "runs" / "star-odyssey-pilot"
SUITE = Path(__file__).with_name("suite.json")
ARM_MODELS = {"gguf-mtp2": "ar-reasoning-q4", "rad-dflash2": "qwen4-rad-dflash2", "rad-no-draft": "qwen4-rad-no-draft"}
LANE = "r9700"
CONTEXT = 65_536
TERMINAL = {"completed", "failed", "cancelled", "canceled", "incomplete", "error", "stopped"}


def call(path, payload=None, timeout=20):
    body = json.dumps(payload).encode() if payload is not None else None
    req = request.Request(f"http://127.0.0.1:8090{path}", body, {"Content-Type": "application/json"})
    try:
        with request.urlopen(req, timeout=timeout) as reply:
            return json.load(reply)
    except error.HTTPError as exc:
        raise RuntimeError(f"{path} returned {exc.code}: {exc.read(1200).decode(errors='replace')}") from exc


def lanes(require_r9700=False):
    stop = time.monotonic() + 300
    while time.monotonic() < stop:
        status = call("/api/status")
        active = {server["target"]: server for server in status["servers"] if server["alive"]}
        if not status["transitioning"] and (not require_r9700 or LANE in active):
            return active
        time.sleep(5)
    raise RuntimeError("Studio is still restoring its deployment.")


def pilot(arm, task, destination, reasoning):
    model = ARM_MODELS[arm]
    workspace = destination / arm
    active = lanes().get(LANE, {})
    if (arm == "gguf-mtp2" and reasoning == "off" and active.get("model") == model
            and (active.get("reasoning_mode"), active.get("reasoning_budget")) != ("auto", -1)):
        call("/api/clients/deploy_lane", {"model": model, "lane": LANE, "context_window": CONTEXT,
                                         "reasoning_mode": "auto", "reasoning_budget": -1}, timeout=600)
    session = call("/api/coding-agent/sessions", {
        "workspace": str(workspace), "create_folder": True, "task": task,
        "model": model, "lane": LANE, "context_window": CONTEXT, "harness": "qwen",
        "command_mode": "off", "verify": False, "max_steps": 36, "reasoning_effort": reasoning,
    }, timeout=60)
    session_id = session["id"]
    route = f"/api/coding-agent/sessions/{session_id}"
    print(f"{arm}: Studio session {session_id}", flush=True)
    deadline = time.monotonic() + 900
    status = None
    try:
        while time.monotonic() < deadline:
            session = call(route)
            status = session["status"]
            if status in TERMINAL:
                break
            warning = (session.get("warning") or "").lower()
            if session.get("approval") or any(word in warning for word in ("stuck", "repeating", "loop")):
                break
            time.sleep(10)
    finally:
        if status not in TERMINAL:
            call(f"{route}/cancel", {})
        session = call(route)
        (destination / f"{arm}.studio.json").write_text(json.dumps(session, indent=2), encoding="utf-8")
    turns = []
    for event in session["events"]:
        if not event.get("run_id"):
            continue
        run = call(f"/api/runs/{event['run_id']}")
        if run.get("model_name") != model or run.get("lane_keys") != [LANE] or run.get("context_window") != CONTEXT:
            raise RuntimeError(f"Studio misattributed run {event['run_id']} for {arm}.")
        turns.append(run)
    (destination / f"{arm}.turns.json").write_text(json.dumps(turns, indent=2), encoding="utf-8")
    if not turns:
        raise RuntimeError(session.get("error") or "No Studio inference records were produced.")
    print(f"{arm}: {session['status']}, {len(turns)} verified Studio turns", flush=True)
    return {"status": session["status"], "session_id": session_id, "verified_turns": len(turns),
            "reasoning_effort": reasoning, "error": session.get("error")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", nargs="+", choices=tuple(ARM_MODELS), default=list(ARM_MODELS))
    parser.add_argument("--reasoning", choices=("default", "off"), default="off")
    args = parser.parse_args()
    old = lanes(require_r9700=True)
    original = old[LANE]
    if any(server.get("inflight") for server in old.values()):
        raise RuntimeError("Studio has an active request. The pilot requires an idle deployment.")
    catalog = {model["id"] for model in call("/api/coding-agent")["models"] if model["exists"]}
    missing = set(ARM_MODELS[arm] for arm in args.arms) - catalog
    if missing:
        raise RuntimeError(f"Missing Studio model registrations: {', '.join(sorted(missing))}")
    task = json.loads(SUITE.read_text(encoding="utf-8"))["combat_pilot_task"]
    destination = RESULTS / datetime.now().strftime("managed-%Y%m%d-%H%M%S-%f")
    destination.mkdir(parents=True)
    summary = {}
    try:
        for arm in args.arms:
            try:
                summary[arm] = pilot(arm, task, destination, args.reasoning)
            except (RuntimeError, TimeoutError, OSError) as exc:
                summary[arm] = {"status": "infrastructure_error", "error": str(exc)}
                print(f"{arm}: {exc}", flush=True)
            (destination / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    finally:
        current = lanes().get(LANE, {})
        if any(current.get(key) != original.get(key) for key in ("model", "context_window", "reasoning_mode", "reasoning_budget")):
            restore = {"model": original["model"], "lane": LANE, "context_window": original["context_window"]}
            for key in ("reasoning_budget", "reasoning_mode"):
                if original.get(key) is not None:
                    restore[key] = original[key]
            call("/api/clients/deploy_lane", restore, timeout=600)
        print(f"Results: {destination}", flush=True)


if __name__ == "__main__":
    main()
