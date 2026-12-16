"""Prepare and score the fixed harness evaluation cases without calling a model."""
from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO))

from dual_gpu_setup.threejs_asset import validate_scene

PROBE = """
import contextlib, json, os, runpy, sys
request = json.load(sys.stdin)
before = json.dumps(request['args'], sort_keys=True)
with open(os.devnull, 'w', encoding='utf-8') as sink, contextlib.redirect_stdout(sink):
    function = runpy.run_path(sys.argv[1])[request['function']]
    value = function(*request['args'])
after = json.dumps(request['args'], sort_keys=True)
print(json.dumps({'value': value, 'input_preserved': before == after}, allow_nan=False))
"""

# Repo cases import a module from the case workspace (-I drops the cwd from sys.path, so it is added explicitly).
REPO_PROBE = """
import contextlib, importlib, json, os, sys
request = json.load(sys.stdin)
sys.path.insert(0, os.getcwd())
before = json.dumps(request['args'], sort_keys=True)
with open(os.devnull, 'w', encoding='utf-8') as sink, contextlib.redirect_stdout(sink):
    function = getattr(importlib.import_module(request['module']), request['function'])
    value = function(*request['args'])
after = json.dumps(request['args'], sort_keys=True)
print(json.dumps({'value': value, 'input_preserved': before == after}, allow_nan=False))
"""
UNITTEST = [sys.executable, "-I", "-B", "-m", "unittest", "discover", "-s", "tests", "-t", "."]


def load_dataset() -> tuple[dict, dict[str, dict], dict[str, dict]]:
    manifest = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
    tasks = {}
    for line in (HERE / "public/tasks.jsonl").read_text(encoding="utf-8").splitlines():
        task = json.loads(line)
        if task["id"] in tasks:
            raise ValueError(f"Duplicate case ID {task['id']}")
        tasks[task["id"]] = task
    key = json.loads((HERE / "private/answer-key.json").read_text(encoding="utf-8"))
    return manifest, tasks, key


def child(root: Path, relative: str) -> Path:
    path = PurePosixPath(relative)
    if (not path.parts or path.is_absolute() or ".." in path.parts
            or any(":" in part or "\\" in part for part in path.parts)):
        raise ValueError(f"Invalid workspace path {relative!r}")
    candidate = root.joinpath(*path.parts)
    if not candidate.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Workspace path points outside the case: {relative}")
    return candidate


def check_isolated(workspace: Path) -> None:
    """Refuse workspaces from which an agent could reach the answer key by walking up the tree."""
    resolved = workspace.resolve()
    if resolved.is_relative_to(REPO.resolve()) or HERE.resolve().is_relative_to(resolved):
        raise ValueError(f"Case workspaces must be outside the repository ({REPO}), so an agent cannot read "
                         "private/answer-key.json. Use e.g. a folder on another drive or under your user profile.")


def prepare(task: dict, workspace: Path) -> None:
    check_isolated(workspace)
    workspace.mkdir(parents=True, exist_ok=True)
    if any(workspace.iterdir()):
        raise ValueError("Prepare requires an empty case workspace.")
    for name, content in task.get("files", {}).items():
        destination = child(workspace, name)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content.encode("utf-8"))
    (workspace / "TASK.md").write_bytes(f"# {task['name']}\n\n{task['prompt']}\n".encode("utf-8"))


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False, separators=(",", ":"))


def read_text(workspace: Path, name: str) -> str | None:
    try:
        return child(workspace, name).read_bytes().decode("utf-8")
    except (OSError, ValueError):
        return None


def read_json(workspace: Path, name: str) -> Any:
    text = read_text(workspace, name)
    try:
        if text is not None:
            value = json.loads(text)
            canonical(value)
            return value
    except (ValueError, RecursionError):
        pass
    return None


def grade_coding(workspace: Path, case_key: dict, timeout: float, runner=subprocess.run) -> tuple[dict[str, bool], dict[str, str]]:
    solution = child(workspace, "solution.py")
    checks = {"solution_present": solution.is_file()}
    issues = {}
    for sample in case_key["tests"]:
        test_id = sample["id"]
        checks[test_id] = False
        if not solution.is_file():
            continue
        try:
            ran = runner([sys.executable, "-I", "-B", "-c", PROBE, str(solution)], cwd=workspace,
                                 input=canonical({"function": case_key["function"], "args": sample["args"]}),
                                 text=True, capture_output=True, timeout=timeout, check=True)
            actual = json.loads(ran.stdout)
            checks[test_id] = (actual.get("input_preserved") is True
                               and canonical(actual.get("value")) == canonical(sample["expected"]))
            if not checks[test_id]:
                issues[test_id] = "Wrong result or input mutation."
        except subprocess.TimeoutExpired:
            issues[test_id] = "Test timed out."
        except subprocess.CalledProcessError as exc:
            issues[test_id] = f"Solution exited with code {exc.returncode}."
        except (OSError, AttributeError, ValueError, RecursionError):
            issues[test_id] = "The solution did not yield a JSON result."
    return checks, issues


def grade_threejs(text: str | None, task: dict, case_key: dict) -> dict[str, bool]:
    checks = {"scene_valid": False, "part_count": False,
              **{f"part_{i}": False for i in range(1, len(case_key["parts"]) + 1)}}
    if text is None:
        return checks
    try:
        scene, bounds = validate_scene(text, task["max_dimensions"])
    except ValueError:
        return checks
    checks["scene_valid"] = True
    checks["part_count"] = bounds["part_count"] == len(case_key["parts"])
    available = scene["parts"].copy()
    for i, part in enumerate(case_key["parts"], 1):
        for j, candidate in enumerate(available):
            if (candidate["shape"] == part["shape"] and candidate["color"].lower() == part["color"].lower()
                    and all(math.isclose(a, b, abs_tol=1e-6, rel_tol=0)
                            for field in ("position", "size") for a, b in zip(candidate[field], part[field]))):
                checks[f"part_{i}"] = True
                available.pop(j)
                break
    return checks


def grade_relevancy(value: Any, case_key: dict) -> dict[str, bool]:
    rows = value.get("candidates") if isinstance(value, dict) else None
    rows = rows if isinstance(rows, list) else []
    expected = case_key["candidates"]
    actual_ids = [row.get("id") if isinstance(row, dict) else None for row in rows]
    by_id = {row["id"]: row for row in rows if isinstance(row, dict) and isinstance(row.get("id"), str)}
    checks = {"format": isinstance(value, dict) and set(value) == {"candidates"}
              and all(isinstance(row, dict) and set(row) == {"id", "score", "decision", "evidence"} for row in rows),
              "rank_order": actual_ids == [row["id"] for row in expected]}
    for row in expected:
        ident = row["id"]
        actual = by_id.get(ident, {})
        checks[f"{ident}_score"] = type(actual.get("score")) is int and actual["score"] == row["score"]
        checks[f"{ident}_decision"] = actual.get("decision") == row["decision"]
        checks[f"{ident}_evidence"] = actual.get("evidence") == row["evidence"]
    return checks


def crlf_only(actual: str | None, wanted: Any) -> bool:
    return (isinstance(actual, str) and isinstance(wanted, str) and actual != wanted
            and actual.replace("\r\n", "\n") == wanted)


def grade_agentic(workspace: Path, task: dict, case_key: dict) -> tuple[dict[str, bool], dict[str, str]]:
    expected = case_key["outputs"]
    issues = {}
    checks = {}
    for name, content in task["files"].items():
        actual = read_text(workspace, name)
        checks[f"preserved:{name}"] = actual == content
        if crlf_only(actual, content):
            issues[f"preserved:{name}"] = "Input rewritten with CRLF line endings; the bytes changed."
    for name, wanted in expected.items():
        actual = read_json(workspace, name) if name.endswith(".json") else read_text(workspace, name)
        checks[f"matches:{name}"] = canonical(actual) == canonical(wanted)
        if crlf_only(actual, wanted):
            # Still a failure (the task asks for byte-for-byte output), but reported so it is not mistaken for
            # wrong content: usually a text-mode write on Windows.
            issues[f"matches:{name}"] = "Content is right but uses CRLF line endings instead of the source's LF."
    try:
        written = {path.relative_to(workspace).as_posix() for path in child(workspace, "out").rglob("*")
                   if path.is_file() or path.is_symlink()}
    except ValueError:
        written = set()
    checks["output_paths"] = written == set(expected)
    if not checks["output_paths"]:
        extra, missing = sorted(written - set(expected)), sorted(set(expected) - written)
        issues["output_paths"] = f"Extra under out/: {extra}; missing: {missing}."
    return checks, issues


def run_unittests(root: Path, timeout: float, runner=subprocess.run) -> tuple[str, str]:
    """Distinguish failed tests from failures to run the test suite."""
    try:
        ran = runner(UNITTEST, cwd=root, text=True, capture_output=True, timeout=timeout,
                     stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        return "error", "Test suite timed out."
    except OSError as exc:
        return "error", f"Test suite could not start: {exc}"
    output = (ran.stderr or "") + "\n" + (ran.stdout or "")
    if not re.search(r"^Ran [1-9]\d* tests? in ", output, re.M) or "Failed to import test module" in output:
        return "error", "The suite did not discover and execute any verifiable tests."
    if ran.returncode == 0:
        return "passed", ""
    tail = output.strip().splitlines()[-3:]
    outcome = "failed" if ran.returncode == 1 and re.search(r"^FAILED \(", output, re.M) else "error"
    return outcome, f"Test suite exit {ran.returncode}: {' | '.join(tail)}"[:400]


def grade_repo(workspace: Path, task: dict, case_key: dict, timeout: float,
               test_timeout: float, runner=subprocess.run) -> tuple[dict[str, bool], dict[str, str]]:
    checks: dict[str, bool] = {}
    issues: dict[str, str] = {}
    for name in case_key["protected"]:
        checks[f"preserved:{name}"] = read_text(workspace, name) == task["files"][name]
        if not checks[f"preserved:{name}"]:
            issues[f"preserved:{name}"] = "Protected file was changed or removed."
    for rule in case_key.get("contains", []):
        text = read_text(workspace, rule["path"])
        checks[f"contains:{rule['id']}"] = text is not None and re.search(rule["regex"], text, re.M) is not None
    for rule in case_key.get("absent", []):
        text = read_text(workspace, rule["path"])
        checks[f"absent:{rule['id']}"] = text is not None and re.search(rule["regex"], text, re.M) is None
    outcome, detail = run_unittests(workspace, test_timeout, runner)
    checks["tests_pass"] = outcome == "passed"
    if detail:
        issues["tests_pass"] = detail
    for sample in case_key.get("probes", []):
        test_id = f"probe:{sample['id']}"
        checks[test_id] = False
        try:
            ran = runner([sys.executable, "-I", "-B", "-c", REPO_PROBE], cwd=workspace,
                                 input=canonical({k: sample[k] for k in ("module", "function", "args")}),
                                 text=True, capture_output=True, timeout=timeout, check=True)
            actual = json.loads(ran.stdout)
            checks[test_id] = (actual.get("input_preserved") is True
                               and canonical(actual.get("value")) == canonical(sample["expected"]))
            if not checks[test_id]:
                issues[test_id] = "Wrong result or input mutation."
        except subprocess.TimeoutExpired:
            issues[test_id] = "Probe timed out."
        except subprocess.CalledProcessError as exc:
            last = (exc.stderr or "").strip().splitlines()[-1:] or [""]
            issues[test_id] = f"Probe exited with code {exc.returncode}: {last[0][:200]}"
        except (OSError, ValueError, RecursionError):
            issues[test_id] = "The probe did not yield a JSON result."
    # Mutation cases: the agent's tests must pass on the real code and fail on each hidden regression.
    for item in case_key.get("mutants", []):
        test_id = f"killed:{item['id']}"
        checks[test_id] = False
        if not checks["tests_pass"]:
            continue
        with tempfile.TemporaryDirectory(prefix="harness-eval-mutant-") as tmp:
            copy = Path(tmp) / "w"
            shutil.copytree(workspace, copy, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", ".git"))
            for name, content in item["files"].items():
                target = child(copy, name)
                if target.is_symlink():
                    raise ValueError(f"Regression fixture is a symbolic link: {name}")
                target.write_bytes(content.encode("utf-8"))
            outcome, detail = run_unittests(copy, test_timeout, runner)
        checks[test_id] = outcome == "failed"
        if not checks[test_id]:
            issues[test_id] = "The tests still pass with this regression." if outcome == "passed" else detail
    return checks, issues


def grade(task: dict, case_key: dict, workspace: Path, *, run_code: bool, timeout: float,
          test_timeout: float = 60.0, runner=subprocess.run) -> dict:
    if not workspace.is_dir():
        raise ValueError("Case workspace does not exist.")
    issues = {}
    category = task["category"]
    if category in ("coding", "repo") and not run_code:
        raise ValueError(f"{category} cases require --run-code to execute the agent's code in your evaluation "
                         "sandbox.")
    if category == "coding":
        checks, issues = grade_coding(workspace, case_key, timeout, runner)
    elif category == "repo":
        checks, issues = grade_repo(workspace, task, case_key, timeout, test_timeout, runner)
    elif category == "threejs":
        checks = grade_threejs(read_text(workspace, "scene.json"), task, case_key)
    elif category == "relevancy":
        checks = grade_relevancy(read_json(workspace, "rankings.json"), case_key)
    else:
        checks, issues = grade_agentic(workspace, task, case_key)
    return {"id": task["id"], "category": category, "passed": all(checks.values()),
            "assertions_passed": sum(checks.values()), "assertions_total": len(checks),
            "assertions": checks, "issues": issues}


def verify(manifest: dict, tasks: dict[str, dict], key: dict[str, dict]) -> dict:
    expected = dict.fromkeys(manifest["categories"], manifest["cases_per_category"])
    counts = Counter(task["category"] for task in tasks.values())
    if set(tasks) != set(key) or counts != expected:
        raise ValueError("Task IDs or category counts do not match the answer key and manifest.")
    probes = 0
    for ident, task in tasks.items():
        if not re.fullmatch(r"(code|three|rel|agent|repo)-[0-9]{2}", ident) or not task["prompt"].strip():
            raise ValueError(f"Invalid case {ident}.")
        case_key = key[ident]
        for name in [*task["deliverables"], *task.get("files", {})]:
            child(HERE, name)
        if task["category"] == "coding":
            samples = case_key["tests"]
            if (not case_key["function"].isidentifier() or len({s["id"] for s in samples}) != len(samples)
                    or any(len(s["args"]) != len(case_key["arguments"]) for s in samples)):
                raise ValueError(f"Invalid coding tests for {ident}.")
            probes += len(samples)
        elif task["category"] == "threejs":
            if not all(grade_threejs(canonical(case_key), task, case_key).values()):
                raise ValueError(f"The reference scene exceeds constraints for {ident}.")
        elif task["category"] == "relevancy":
            candidates = case_key["candidates"]
            if len({r["id"] for r in candidates}) != 4 or candidates != sorted(candidates, key=lambda r: (-r["score"], r["id"])):
                raise ValueError(f"Invalid reference ranking for {ident}.")
            for row in candidates:
                evidence = row["evidence"]
                score = sum(points for i, points in enumerate((30, 25, 20, 15, 10), 1) if f"C{i}" in evidence)
                decision = ("advance" if score >= 70 and {"C1", "C2"} <= set(evidence)
                            else "review" if score >= 50 else "decline")
                if row["score"] != score or row["decision"] != decision:
                    raise ValueError(f"Inconsistent relevance score for {ident}/{row['id']}.")
        elif task["category"] == "repo":
            files = task["files"]
            named = [*case_key["protected"], *[r["path"] for r in case_key.get("contains", [])
                                               + case_key.get("absent", [])]]
            modules = {s["module"].replace(".", "/") for s in case_key.get("probes", [])}
            if (not files or any(name not in files and name not in case_key["reference_files"] for name in named)
                    or any(f"{m}.py" not in files and f"{m}/__init__.py" not in files for m in modules)
                    or any(name not in files for m in case_key.get("mutants", []) for name in m["files"])
                    or not (case_key.get("probes") or case_key.get("mutants"))
                    or "tests/__init__.py" not in files):
                raise ValueError(f"Inconsistent repo case {ident}.")
            for name in case_key["reference_files"]:
                child(HERE, name)
            probes += len(case_key.get("probes", []))
        elif set(task["deliverables"]) != set(case_key["outputs"]) or not task["files"]:
            raise ValueError(f"Fixture or expected outputs missing for {ident}.")
    return {"suite": manifest["id"], "cases": len(tasks), "categories": dict(counts), "hidden_probes": probes}


def selftest(tasks: dict[str, dict], key: dict[str, dict], timeout: float, test_timeout: float) -> dict:
    """For each repo case: the untouched fixture must fail and the private reference fix must pass."""
    results = {}
    for ident, task in tasks.items():
        if task["category"] != "repo":
            continue
        with tempfile.TemporaryDirectory(prefix="harness-eval-selftest-") as tmp:
            untouched, fixed = Path(tmp) / "untouched", Path(tmp) / "fixed"
            prepare(task, untouched)
            prepare(task, fixed)
            for name, content in key[ident]["reference_files"].items():
                target = child(fixed, name)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content.encode("utf-8"))
            before = grade(task, key[ident], untouched, run_code=True, timeout=timeout, test_timeout=test_timeout)
            after = grade(task, key[ident], fixed, run_code=True, timeout=timeout, test_timeout=test_timeout)
        results[ident] = {"untouched_fails": not before["passed"],
                          "untouched_assertions": f"{before['assertions_passed']}/{before['assertions_total']}",
                          "reference_passes": after["passed"],
                          "reference_issues": after["issues"]}
    return {"passed": all(r["untouched_fails"] and r["reference_passes"] for r in results.values()),
            "cases": results}


RUN_FIELDS = ("harness", "lane", "attempt")
METRIC_FIELDS = ("seconds", "first_prompt_tokens", "total_tokens", "tool_calls", "retries")


def record(path: Path, entry: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(canonical(entry) + "\n")


def median(values: list[float]) -> float | None:
    values = sorted(values)
    if not values:
        return None
    mid = len(values) // 2
    return values[mid] if len(values) % 2 else (values[mid - 1] + values[mid]) / 2


def report(path: Path, tasks: dict[str, dict]) -> dict:
    """Aggregate recorded attempts: per lane, harness and category.

    A case's accuracy is its mean pass rate over attempts (so 3-5 attempts per case smooth sampling noise);
    a category's accuracy is the mean over its cases. Harnesses are also compared over the cases every harness
    on that lane attempted, so partial coverage cannot inflate a score."""
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    runs: dict[tuple[str, str], dict[str, list[dict]]] = {}
    unsupported: dict[tuple[str, str], set[str]] = {}
    for row in rows:
        key = (row["lane"], row["harness"])
        if row.get("unsupported"):
            unsupported.setdefault(key, set()).add(row["id"])
        else:
            runs.setdefault(key, {}).setdefault(row["id"], []).append(row)
    categories = sorted({task["category"] for task in tasks.values()})
    lanes: dict[str, dict] = {}
    for lane in sorted({lane for lane, _ in [*runs, *unsupported]}):
        harnesses = sorted({h for (l, h) in [*runs, *unsupported] if l == lane})
        attempted = {h: set(runs.get((lane, h), {})) for h in harnesses}
        shared = set.intersection(*attempted.values()) if attempted else set()
        lane_out = {"shared_cases": len(shared), "harnesses": {}}
        for harness in harnesses:
            cases = runs.get((lane, harness), {})
            out = {}
            for category in categories:
                ids = [i for i, t in tasks.items() if t["category"] == category]
                done = [i for i in ids if i in cases]
                attempts = [a for i in done for a in cases[i]]
                passed = [a for a in attempts if a["passed"]]

                def accuracy(subset: list[str]) -> float | None:
                    return (round(sum(sum(a["passed"] for a in cases[i]) / len(cases[i]) for i in subset)
                                  / len(subset), 4) if subset else None)

                out[category] = {
                    "coverage": f"{len(done)}/{len(ids)}",
                    "unsupported": len([i for i in ids if i in unsupported.get((lane, harness), set())]),
                    "attempts": len(attempts),
                    "accuracy": accuracy(done),
                    "accuracy_shared": accuracy([i for i in done if i in shared]),
                    "assertion_rate": (round(sum(a["assertions_passed"] / a["assertions_total"] for a in attempts)
                                             / len(attempts), 4) if attempts else None),
                    "median_seconds_to_valid": median([a["seconds"] for a in passed if a.get("seconds") is not None]),
                    **{f"median_{m}": median([a[m] for a in attempts if a.get(m) is not None])
                       for m in METRIC_FIELDS if m != "seconds"},
                }
            complete = all(out[c]["coverage"].split("/")[0] == out[c]["coverage"].split("/")[1] for c in categories)
            out["overall"] = (round(sum(out[c]["accuracy"] for c in categories) / len(categories), 4)
                              if complete else "incomplete: compare per category or over shared cases")
            lane_out["harnesses"][harness] = out
        lanes[lane] = lane_out
    return {"source": str(path), "attempts": len([r for r in rows if not r.get("unsupported")]), "lanes": lanes}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("verify", help="Verify dataset structure and reference constraints")
    setup = actions.add_parser("prepare", help="Write the public task and fixtures into an empty workspace")
    score = actions.add_parser("grade", help="Grade deliverables in a case workspace")
    for command in (setup, score):
        command.add_argument("case_id")
        command.add_argument("workspace", type=Path)
    check = actions.add_parser("selftest", help="Repo cases: untouched fixture fails, private reference fix passes")
    for command in (score, check):
        command.add_argument("--run-code", action="store_true",
                             help="Execute the agent's code (coding and repo cases) in your evaluation sandbox")
        command.add_argument("--timeout", type=float, default=5.0, help="Seconds allowed per hidden probe")
        command.add_argument("--test-timeout", type=float, default=60.0,
                             help="Seconds allowed per unittest run (repo cases)")
    skip = actions.add_parser("unsupported", help="Record that a harness cannot attempt a case")
    skip.add_argument("case_id")
    summary = actions.add_parser("report", help="Aggregate a results file written by grade --record")
    summary.add_argument("results", type=Path)
    for command in (score, skip):
        command.add_argument("--record", type=Path, help="Append the outcome to this JSONL results file")
        command.add_argument("--harness", help="Harness id, e.g. opencode (required with --record)")
        command.add_argument("--lane", help="Lane id, e.g. r9700 (required with --record)")
    score.add_argument("--attempt", type=int, help="Attempt number for repeated runs (required with --record)")
    score.add_argument("--seconds", type=float, help="Wall time of the attempt")
    score.add_argument("--first-prompt-tokens", type=int,
                       help="Prompt tokens of the harness's first model request (system prompt + tools + task)")
    score.add_argument("--total-tokens", type=int, help="Prompt + completion tokens over the attempt")
    score.add_argument("--tool-calls", type=int, help="Tool calls the runner observed")
    score.add_argument("--retries", type=int, help="Retries the runner observed")
    args = parser.parse_args()
    try:
        manifest, tasks, key = load_dataset()
        if args.action in ("grade", "unsupported") and args.record:
            needed = ("harness", "lane", "attempt") if args.action == "grade" else ("harness", "lane")
            missing = [f"--{name}" for name in needed if getattr(args, name) is None]
            if missing:
                raise ValueError(f"--record needs {', '.join(missing)}.")
        if args.action in ("grade", "selftest") and not all(
                math.isfinite(v) and v > 0 for v in (args.timeout, args.test_timeout)):
            raise ValueError("Timeouts must be finite and positive.")
        if args.action == "verify":
            result = verify(manifest, tasks, key)
        elif args.action == "selftest":
            if not args.run_code:
                raise ValueError("selftest runs the reference code; pass --run-code.")
            result = selftest(tasks, key, args.timeout, args.test_timeout)
        elif args.action == "report":
            result = report(args.results, tasks)
        elif args.action == "unsupported":
            task = tasks.get(args.case_id)
            if task is None:
                raise ValueError(f"Unknown case {args.case_id}.")
            result = {"id": task["id"], "category": task["category"], "unsupported": True}
            if args.record:
                record(args.record, {**result, "harness": args.harness, "lane": args.lane})
        else:
            task = tasks.get(args.case_id)
            if task is None:
                raise ValueError(f"Unknown case {args.case_id}.")
            workspace = args.workspace.resolve()
            if args.action == "prepare":
                prepare(task, workspace)
                result = {"id": task["id"], "workspace": str(workspace)}
            else:
                result = grade(task, key[args.case_id], workspace, run_code=args.run_code, timeout=args.timeout,
                               test_timeout=args.test_timeout)
                if args.record:
                    record(args.record, {
                        "id": result["id"], "category": result["category"], "passed": result["passed"],
                        "assertions_passed": result["assertions_passed"],
                        "assertions_total": result["assertions_total"],
                        **{name: getattr(args, name) for name in RUN_FIELDS},
                        **{name: getattr(args, name) for name in METRIC_FIELDS if getattr(args, name) is not None}})
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))
    return int(result.get("passed") is False)


if __name__ == "__main__":
    raise SystemExit(main())
