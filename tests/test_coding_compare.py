"""The model comparison in Analytics."""
from __future__ import annotations

from dual_gpu_setup.coding_compare import compare, tasks
from test_coding_agent import DONE, LOOK, WRITE, run, studio, submit  # noqa: F401 - fixtures and helpers


def call(model="A", role="developer", at="1", speed=10.0, tokens=100, status="completed", session="s", **settings):
    return {"model_name": model, "target": "r9700", "agent_role": role, "created_at": at, "status": status,
            "usage": {"output_tokens": tokens}, "timing": {"tokens_per_second": speed, "time_to_first_token_ms": 50},
            "configuration": {"coding_session_id": session, **settings}}


def review(verdict, round_no=1, at="5", session="s"):
    return {"session_id": session, "created_at": at, "verdict": verdict, "round": round_no}


def test_speed_is_the_median_and_ignores_tiny_replies():
    runs = [call(speed=10), call(speed=20), call(speed=90), call(speed=999, tokens=2), call(status="failed", speed=None),
            call(status="cancelled", speed=None)]
    [row] = compare(runs, [], {})
    assert (row["tokens_per_second"], row["calls"], row["failed"], row["prefill_tokens_per_second"]) == (20, 6, 1, None)


def test_models_harnesses_and_jobs_are_kept_apart():
    runs = [call(harness="qwen"), call(harness="claude", speed=30), call(session="old"), call("B", "reviewer", harness="qwen")]
    rows = [(r["model"], r["harness"], r["role"]) for r in compare(runs, [], {"old": "opencode"})]
    assert rows == [("A", "claude", "developer"), ("A", "qwen", "developer"), ("A", "opencode", "developer"),
                    ("B", "studio", "reviewer")]


def test_a_task_counts_once_however_many_reviews_it_took():
    found = tasks([review("fail"), review("pass", 2), review("pass"), review("fail"), review("fail", 2), review("error")])
    assert [(t["verdict"], t["first_try"]) for t in found] == [("pass", False), ("pass", True), ("fail", False)]


def test_a_review_counts_for_the_model_that_wrote_the_work():
    runs = [call("A", at="1"), call("B", at="6"), call("R", "reviewer", at="4")]
    rows = {r["model"]: (r["reviewed"], r["passed"], r["first_try"])
            for r in compare(runs, [review("fail", at="5"), review("pass", at="7"), review("pass", at="8", session="gone")], {})}
    assert rows == {"A": (1, 0, 0), "B": (1, 1, 1), "R": (0, 0, 0)}


def test_a_real_session_shows_up_in_the_dashboard(studio, tmp_path):  # noqa: F811
    run(studio, tmp_path / "x", [WRITE, DONE, LOOK, submit("pass")], verify=True)
    status, data = studio.get("/api/dashboard")
    assert status == 200
    rows = {r["role"]: r for r in data["coding_models"]}
    made = rows["developer"]
    assert (made["model"], made["harness"], made["passed"], made["reviewed"], made["first_try"]) == ("builder", "Studio", 1, 1, 1)
    assert made["tokens_per_second"] == 60 and rows["reviewer"]["reviewed"] == 0
    assert made["gpu"] == studio.state.config.lanes[0].display
    assert studio.get("/api/dashboard?end_date=2001-01-01")[1]["coding_models"] == []
