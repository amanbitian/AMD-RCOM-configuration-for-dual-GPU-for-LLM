"""How each model does in the coding agent: how fast it is, and whether its work passes review."""
from __future__ import annotations

from statistics import median
from typing import Any

DEVELOPER, REVIEWER = "developer", "reviewer"
ENOUGH_TOKENS = 20  # a shorter reply says little about writing speed


def _figure(runs: list[dict], part: str, name: str) -> float | None:
    values = [run[part][name] for run in runs if (run.get(part) or {}).get(name) is not None]
    return round(median(values), 1) if values else None


def tasks(reviews: list[dict]) -> list[dict]:
    """Reviews, oldest first -> what came of each reviewed task. Review 1 begins one; later ones check its fixes."""
    found: dict[str, dict] = {}
    done: list[dict] = []
    for review in reviews:
        session = review["session_id"]
        if review["round"] == 1 or session not in found:
            found[session] = {"session_id": session, "at": review["created_at"], "first_try": review["verdict"] == "pass"}
            done.append(found[session])
        found[session]["verdict"] = review["verdict"]
    return [task for task in done if task["verdict"] != "error"]  # a review that could not run says nothing


def compare(runs: list[dict], reviews: list[dict], harness_of: dict[str, str]) -> list[dict[str, Any]]:
    """One row for each model, GPU, harness and job. `harness_of`: session -> harness, for runs that do not say."""
    groups: dict[tuple, list[dict]] = {}
    sessions: dict[str, list[tuple[str, tuple]]] = {}
    for run in runs:
        settings = run.get("configuration") or {}
        session = settings.get("coding_session_id") or ""
        role = run.get("agent_role") or DEVELOPER
        harness = "studio" if role == REVIEWER else settings.get("harness") or harness_of.get(session) or "studio"
        key = (run["model_name"], run["target"], harness, role)
        groups.setdefault(key, []).append(run)
        if role == DEVELOPER:
            sessions.setdefault(session, []).append((run["created_at"], key))

    results: dict[tuple, list[dict]] = {}
    for task in tasks(reviews):
        # the work of whichever model wrote last before the review
        before = [item for item in sessions.get(task["session_id"], ()) if item[0] <= task["at"]]
        if before:
            results.setdefault(max(before)[1], []).append(task)

    rows = []
    for key, group in groups.items():
        model, target, harness, role = key
        finished = [run for run in group if run.get("status") == "completed"]
        long_enough = [run for run in finished if ((run.get("usage") or {}).get("output_tokens") or 0) >= ENOUGH_TOKENS]
        reviewed = results.get(key, [])
        rows.append({
            "model": model, "target": target, "harness": harness, "role": role, "calls": len(group),
            "failed": sum(run.get("status") == "failed" for run in group),
            "tokens_per_second": _figure(long_enough, "timing", "tokens_per_second"),
            "prefill_tokens_per_second": _figure(finished, "timing", "prefill_tokens_per_second"),
            "first_token_ms": _figure(finished, "timing", "time_to_first_token_ms"),
            "reviewed": len(reviewed), "passed": sum(task["verdict"] == "pass" for task in reviewed),
            "first_try": sum(task["first_try"] for task in reviewed)})
    return sorted(rows, key=lambda r: (r["role"] != DEVELOPER, -(r["tokens_per_second"] or 0), r["model"]))
