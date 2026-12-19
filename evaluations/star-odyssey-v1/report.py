"""Score trusted Star Odyssey grader records. This command never runs model-generated code."""

import argparse
import json
from pathlib import Path
from statistics import mean, median


SUITE = Path(__file__).with_name("suite.json")
TEST_STOPS = {"timeout", "step_limit", "failed_to_complete"}
UNSCORED = {"infrastructure_error", "missing_telemetry", "unsupported"}


def load_suite():
    suite = json.loads(SUITE.read_text(encoding="utf-8"))
    cases = {case["id"]: case for case in suite["cases"]}
    if len(cases) != len(suite["cases"]) or any(sum(case["checks"].values()) != 100 for case in cases.values()):
        raise ValueError("Case IDs must be unique and each case must have exactly 100 points.")
    return suite, cases


def score_record(record, case):
    status = record["status"]
    if status in UNSCORED:
        if not record.get("reason"):
            raise ValueError("Unscored attempts need a reason.")
        return None
    if status != "graded" and status not in TEST_STOPS:
        raise ValueError(f"Unknown attempt status: {status}")
    run_ids = record.get("studio_run_ids")
    if not record.get("studio_session_id") or not isinstance(run_ids, list) or not run_ids or not all(run_ids):
        raise ValueError("A scored attempt needs the Studio session ID and inference run IDs.")
    weights = case["checks"]
    results = record["checks"]
    if results.keys() != weights.keys():
        raise ValueError("Grader record must contain every rubric check exactly once.")
    fractions = {}
    for name, counts in results.items():
        passed, total = counts["passed"], counts["total"]
        if type(passed) is not int or type(total) is not int or not 0 <= passed <= total or not total:
            raise ValueError(f"Invalid assertion counts for {name}.")
        fractions[name] = passed / total
    if status in TEST_STOPS and "independent_completion_within_budget" in fractions:
        fractions["independent_completion_within_budget"] = 0
    return sum(weights[name] * fraction for name, fraction in fractions.items())


def build_report(suite, cases, records):
    expected = range(1, suite["repetitions"] + 1)
    attempts = {}
    seen_run_ids = set()
    for record in records:
        if record["suite"] != suite["id"]:
            raise ValueError("Result belongs to a different suite version.")
        arm, case, attempt = (record[key] for key in ("arm", "case", "attempt"))
        identity = (arm, case, attempt)
        if arm not in suite["arms"] or case not in cases or type(attempt) is not int or attempt not in expected:
            raise ValueError(f"Unexpected attempt {identity}.")
        if identity in attempts:
            raise ValueError(f"Duplicate attempt {identity}.")
        for run_id in record.get("studio_run_ids", []):
            if not isinstance(run_id, str) or not run_id.strip() or run_id in seen_run_ids:
                raise ValueError(f"Invalid or reused Studio run ID in {identity}.")
            seen_run_ids.add(run_id)
        attempts[identity] = (score_record(record, cases[case]), record)

    report = {"suite": suite["id"], "arms": {}}
    for arm in suite["arms"]:
        scores = {}
        for case in cases:
            matching = [attempts[arm, case, attempt] for attempt in expected if (arm, case, attempt) in attempts]
            values = [score for score, _ in matching if score is not None]
            completed = [(score, row) for score, row in matching if row["status"] == "graded"]
            seconds = [row["elapsed_seconds"] for _, row in completed if "elapsed_seconds" in row]
            scores[case] = {
                "points": round(mean(values), 2) if values else None,
                "scored_attempts": len(values),
                "planned_attempts": suite["repetitions"],
                "completed": len(completed),
                "all_assertions_passed": sum(score == 100 for score, _ in completed),
                "median_completed_seconds": round(median(seconds), 2) if seconds else None,
                "attempts": [
                    {"attempt": row["attempt"], "points": round(score, 2) if score is not None else None,
                     "status": row["status"], "reason": row.get("reason"),
                     "studio_run_ids": row.get("studio_run_ids", []),
                     "studio_session_id": row.get("studio_session_id")}
                    for score, row in matching
                ],
            }
        complete = all(result["scored_attempts"] == suite["repetitions"] for result in scores.values())
        report["arms"][arm] = {"overall_points": round(mean(row["points"] for row in scores.values()), 2)
                              if complete else None, "coverage_complete": complete, "cases": scores}
    report["comparable"] = all(arm["coverage_complete"] for arm in report["arms"].values())
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", nargs="?", type=Path, help="Trusted per-attempt grader records in JSONL form.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    suite, cases = load_suite()
    if args.records is None:
        print(f"{suite['id']}: {len(cases)} cases, {len(suite['arms'])} arms, {suite['repetitions']} repetitions per case.")
        return
    records = [json.loads(line) for line in args.records.read_text(encoding="utf-8").splitlines() if line.strip()]
    output = json.dumps(build_report(suite, cases, records), indent=2) + "\n"
    if args.output:
        args.output.write_text(output, encoding="utf-8")
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
