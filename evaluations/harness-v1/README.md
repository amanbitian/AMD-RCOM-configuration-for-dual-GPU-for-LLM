# Dual-GPU harness evaluation

This suite contains 30 synthetic benchmark cases. Each of the five categories has six cases and carries 20% of a
complete score.

| Category | Deliverable | Grading |
| --- | --- | --- |
| Coding ability | `solution.py` | Five hidden input/output probes per function, including edge cases and input preservation |
| Three.js creation | `scene.json` | Valid scene, matching part count, shapes, dimensions, positions, colors and overall bounds |
| Relevancy scoring | `rankings.json` | Rubric scores, evidence references, decisions and rank order for four synthetic candidates per case |
| Agentic tasks | Files under `out/` | Expected results from supplied files, exact output paths and unchanged input fixtures |
| Repo work | Edits to a small multi-file Python repository | Hidden probes, the visible test suite, protected files unchanged, rename rules, and for test writing, hidden regressions the agent's tests must catch |

## What this suite does and does not measure

The first four categories ask for one small deliverable from a short prompt. Coding, Three.js and relevancy need no
file reading, so a plain API call can solve them; they mostly measure **the model plus each harness's overhead**
(prompt size, writing the right file at the right path, tool-call reliability on these models). The Three.js
category checks declarative scene arithmetic, not Three.js code.

The **repo work** category is the one that separates harnesses. Each case is a small repository with a
`tests/` suite (`python -m unittest discover -s tests -t .`, standard library only):

| Case | What it tests |
| --- | --- |
| repo-01 | Find and fix the cause of failing tests (two rounding bugs in two files) without editing the tests |
| repo-02 | A feature that touches three modules, keeping existing behaviour and tests |
| repo-03 | Rename a function across modules, exports and docs, including an attribute-style caller, with one compatibility alias |
| repo-04 | Follow a traceback in a log file to the bug and fix it to match the docstring |
| repo-05 | Make settings match a spec in a 40-file tree, with decoy constants elsewhere that must not be touched |
| repo-06 | Write tests that pass on the real code and fail on four hidden regressions (mutation testing) |

Still not covered: long multi-turn sessions, very large repositories, non-Python stacks, and a real Three.js page
(that needs a browser to render and judge, which this standard-library grader does not do).

## Model and GPU pairings

| GPU | Local model |
| --- | --- |
| R9700 | Qwen3.8-27B Q4_K_M |
| RX 9070 XT | Qwen4-35B-A3B UD-Q3_K_XL |

`manifest.json` contains the exact local weight paths. Record the actual runtime, context, reasoning settings, and
GPU placement for each run. Check the loaded model and VRAM before scoring. Freeze those settings across harnesses
on each lane.

* **Context: start at 32,768 tokens, not 8,192.** OpenCode 1.18.35's first request carries about 22K characters of
  system prompt plus 11-15K characters of tool schemas before the task (measured against a mock gateway; roughly
  9-10K tokens). At 8K a full harness fails from prompt size alone. Record each harness's first-request prompt
  tokens (`--first-prompt-tokens`) so overhead is visible.
* **RX 9070 XT lane:** the UD-Q3_K_XL files total about 31 GB against 16 GB of VRAM, so much of the model runs off
  the GPU. Its timings mostly reflect that offload; compare harnesses within the lane, not across lanes.

## Comparing harnesses

Run the five pilot cases in `manifest.json` first. They cover one case per category. The full benchmark repeats the
same 30 cases on both model/GPU pairings. Within a pairing, give each eligible harness the same prompt and starting
files, equivalent tool access, and the same time and retry allowance. Use a fresh workspace for each attempt and
retain the first submission of each attempt.

* **Repeat each case 3 times or more** (`attempts_per_case` in the manifest) with a fresh workspace per attempt.
  With six cases per category, one case is about 17 points; a single attempt cannot separate harnesses that differ
  by one or two cases. A case's accuracy is its mean pass rate over attempts.
* **Report partial credit too.** A case passes only if every assertion passes; `assertion_rate` shows near-misses.
* **Coverage.** Studio currently covers the Three.js subset; Cline is configured by hand in its UI. Record cases a
  harness cannot attempt with `unsupported`. Compare accuracy over shared cases (`accuracy_shared`) and report
  coverage alongside it. An overall score is only given when all five categories are fully covered.
* **Direct API baseline:** give it the TASK.md text plus the fixture file contents inline, and have the runner write
  the returned file contents to the deliverable paths. Record that it has no tools. For repo cases it would have to
  return whole edited files; record them as `unsupported` unless your runner does that.

Report each category separately, with accuracy, median time to a valid result, and any token, tool-call and retry
counts the runner exposes. Attribute differences between the two lanes to the model/GPU pairing.

## Keep the answer key out of reach

**Prepare case workspaces outside the repository.** An agent with read, glob or grep tools can otherwise walk up to
`evaluations/harness-v1/private/answer-key.json` (OpenCode's `external_directory` deny and Studio's workspace jail
are not proof against this: the former is unverified, the latter allows any registered project). `prepare` refuses a
workspace inside the repository. Supply harnesses only with the prepared `TASK.md` and any case fixtures. Use the
same declarative scene format for every Three.js harness and convert it through the shared Studio asset builder.

## Prepare, grade and report

In the local dashboard, **Benchmarks** runs an individual case on a loaded model and saves the
grade and elapsed time. Set `agent_jobs_enabled = true` under `[project]` and restart Studio to
enable the panel. OpenCode uses its installed CLI with file tools in a temporary case workspace.
Cases that execute Python use a local Docker `python:3.12-slim` image for isolated grading.
The dashboard shows whether the grader is ready. **Three.js Creator** generates custom assets
with the Studio skill and offers an interactive preview and an `asset.mjs` download.

From the repository root. These commands prepare and grade files locally; they do not launch model servers.

```powershell
python evaluations/harness-v1/grade.py verify
python evaluations/harness-v1/grade.py prepare three-04 D:/harness-eval/opencode-r9700-three-04-a1
python evaluations/harness-v1/grade.py grade three-04 D:/harness-eval/opencode-r9700-three-04-a1 --record D:/harness-eval/results.jsonl --harness opencode --lane r9700 --attempt 1 --seconds 84 --first-prompt-tokens 9800
python evaluations/harness-v1/grade.py unsupported code-01 --record D:/harness-eval/results.jsonl --harness studio --lane r9700
python evaluations/harness-v1/grade.py report D:/harness-eval/results.jsonl
```

For coding and repo cases, invoke `grade` with `--run-code` inside the evaluation sandbox: it executes the agent's
code. The grader runs each hidden probe in a separate Python process with a per-probe timeout (`--timeout`, default
5 s) and each unittest run with `--test-timeout` (default 60 s). For repo-06 it copies the workspace to a temporary
folder once per hidden regression and runs the agent's tests there. For agents, grade the actual written files. A
completion message alone supplies no output evidence.

The repo cases are generated by `build_repo_cases.py` (re-running it replaces only the repo-* entries). Their
reference fixes live only in the private key. After changing them, check that each untouched fixture fails and each
reference fix passes:

```powershell
python evaluations/harness-v1/grade.py selftest --run-code
```

Agentic outputs that are copied text must match byte for byte. If the content is right but written with CRLF line
endings (a text-mode write on Windows), the case still fails and `issues` says so, so it is not mistaken for wrong
content. Extra files under `out/` are listed in `issues`.

## Changes from the first draft

* New repo work category (repo-01 .. repo-06) and a `selftest` command; category weight now 20%.
* Context raised from 8,192 to 32,768 tokens; repeated attempts and `grade --record` / `report` added.
* `prepare` refuses workspaces inside the repository.
* Wording that made the reference answer a judgment call was tightened, without changing any reference answer:
  rel-01 B02 E3, rel-02 P02 E1 and P04 E1 (analysis delivered to a team), rel-03 G03 E2, rel-05 Q02 E5 and Q03 E3
  (repeatable checklist), rel-06 M03 E2/E4 (one line per criterion) and M04 E3 (a shipped procedure), and agent-06
  now defines `next_attempt` as `attempts + 1`.
