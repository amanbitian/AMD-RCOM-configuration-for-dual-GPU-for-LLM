# Star Odyssey coding-agent comparison

This suite compares three configurations of Qwen4-35B-A3B on the Windows R9700. The unit of comparison is an independent Qwen Code session launched from Dual GPU Studio. The cases use the user's Star Odyssey brief, including a 20 Hz authoritative co-op simulation, a bounded JSON Dungeon Master, original procedural low-poly scenery, and an act transition that reacts to a squad choice.

[`suite.json`](suite.json) contains the complete shared prompt, each task prompt, expected deliverables, exact rubric weights, and the intended run settings. The weights cover six skill areas equally. Each case starts at 100 available points. The public prompt and rubric are identical across configurations. Reference answers and assertions remain in the grader's workspace.

## Comparison settings

| Configuration | What changes |
| --- | --- |
| `gguf-mtp2` | Existing Unsloth UD-Q4_K_XL GGUF in the current llama.cpp ROCm build, MTP limit 2 and microbatch 1024 |
| `rad-dflash2` | Existing IQ4R-V4 `.rad` in Brilliance, the production-speed adaptive DFlash2 profile and the n-gram table in RAM |
| `rad-no-draft` | Same Brilliance build, file, cache type and RAM placement, with model drafting and prompt-lookup drafting disabled |

The two Brilliance rows give a drafting comparison on the same target quantization. The GGUF versus Brilliance comparison covers the complete engine and quantization configurations. Record the actual draft mode, quantization, engine build, GPU, KV cache precision and effective context for every arm. Preserve each arm's intended speed settings. Use the same harness version, effective 65,536-token window, output reserve, shared reasoning setting, tool contract, task deadline and step budget. If an engine cannot honor a shared generation setting, disclose the effective values before scoring.

## Grader work for the six cases

| Case | Evidence and hidden checks |
| --- | --- |
| Combat | Drive the server with simulated input and a fixed clock. Check forged client stats, cross-room messages, duplicate input and reconnect. Assert exact tick, cooldown, damage, boss phase and progression outcomes. Inject a delayed DM and malformed response to check server responsiveness and fallback. |
| DM logic | Supply scenario variants with different squad abilities, resources, branch flags and prior actions. Grade structured decision fields and evidence IDs against known allowable outcomes. Allow multiple valid solutions. Replay effects against the rules to check legal ranges and counterplay. |
| Recap | Supply event IDs, a repeated event, a retracted event, a wipe or victory, conflicting decoy logs, and a canonical final snapshot. Use the structured fact and evidence fields for coverage, chronology and attribution. Check prose length and contradictions detectable against the fixtures. This measures factual summarization under constraints. |
| Arena web | Build the generated client inside a disposable offline environment. Use a pinned Chromium build and a deterministic mock WebSocket feed. Drive desktop keyboard and touch-sized viewport inputs. Check rendered pixels, camera, HUD and remote position changes. Mount and leave repeatedly to detect leaked listeners and scene objects. |
| Scout droid | Load the exported factory, inspect the object graph and measure geometry bounds, pivot, attachments and triangle count. Render fixed viewpoints under stable lighting. Grade silhouette by measurable visibility of required features and coarse image geometry. Save the views for human inspection of style. |
| Agent workflow | Use a starter repo with a seeded replay bug. Run the same hidden contract checks over every attempt. Run the model-authored test against the fixed code and a mutation that reintroduces the bug. Check allowed file changes, independent completion and whether the handoff matches observed evidence. |

For each criterion, multiple hidden assertions may produce partial credit. A criterion worth 25 points with three passes out of five contributes 15 points. Cases with time or step limits can still earn points on the artifacts left behind. Record completion, model/tool calls, test iterations, elapsed time, errors and any compaction separately. Intentional human assistance invalidates the unattended attempt. Infrastructure and logging failures stay visible as unscored results. They must never be presented as model errors.

## Intended one-trigger workflow

1. Prepare six versioned starter workspaces, including the fixed combat fixture, DM and recap JSON schemas, Three.js client starter and broken repository. Ship visible examples with the starters. Keep randomized hidden fixtures and answer keys outside the model workspace. Run reference solutions, incomplete examples and seeded mutations through the grader before enabling the suite.
2. Preflight the gateway, Qwen Code, both model files, sandbox, test tooling and browser. Start each arm on the R9700 in turn. Verify the actual version, context and draft settings from startup metadata. Obtain a Studio session ID and a recorded inference run ID from an actual tool-using smoke test. Confirm the recorded lane, tokens, timings and available hardware samples, and verify the request and reply can be retrieved. A backend that cannot pass the logging preflight stays unscored.
3. Launch sessions using Studio's Coding Agent API with Qwen Code selected explicitly. Supply only the common prompt, case prompt, visible starter and public constraints. Give each attempt a fresh workspace and conversation. Use a separate grading process. Run generated code and any unattended test commands inside a disposable environment with a read-only grader mount, bounded resources, and network access restricted to what the inference path needs. An unexpected tool approval ends the attempt without waiting for human input.
4. Run the arms sequentially to avoid sharing the R9700. Recreate workspaces between attempts and rotate arm order across repetitions if startup cost permits. Run one smoke task per arm first, then the full matrix of 6 cases × 3 configurations × 3 repetitions, or 54 scored attempts. The case deadline is 15 minutes. Model startup and shutdown time are measured separately. Persist checkpoints after every attempt so a rerun resumes completed work. Stop and reap the owned backend on timeout and restore the prior deployment at the end, including after a failed arm.
5. Record Qwen Code session IDs, Studio inference run IDs for every model call including summarization, model and lane, prompts and replies via Studio request history, tokens, timing, GPU metrics, draft metrics when available, context usage, compaction, patches, test output and screenshots. Associate the hidden grades with the session and inference run IDs. If required history or telemetry cannot be verified, mark that attempt unscored. Never write credentials to the artifacts.
6. Grade the saved artifacts with the frozen rubric and generate a side-by-side report. Show category points, pass count, coverage, median time, tokens and compactions. Keep speed separate from quality. Show disputed or divergent trials through the individual records and screenshots. Publish a comparable overall score only after all arms have complete graded coverage.

## Playable game acceptance

Deliver one integrated Star Odyssey build alongside the comparison report. Start with a two-player vertical slice to exercise the normal entry points early, then build out the three-act, 2–4 player campaign with a 30–40 minute pacing target. Use the model results to choose which implementation to carry forward. Keep the original submissions and their scores so later integration fixes do not affect the independent comparison.

Treat the game as ready only after a clean launch and a browser playthrough from lobby room code to final epilogue. Check hero creation, authoritative combat, XP and perks, a choice that changes a later encounter, the final boss, and a defeat and restart path. Verify joining with four players, keyboard and touch controls, and progress through an invalid or timed-out DM response. Include the launch command, player URL, and the playthrough evidence. Record the observed playthrough duration so the pacing target can be verified.

## Current implementation

This directory contains the suite definition, report scorer and supervised combat pilot. The scored starters, hidden graders, and full-suite orchestration still need implementation. The pilot replays the recorded combat prompt in an empty workspace through Studio and Qwen Code. It verifies each saved model turn, saves the transcripts and restores the prior lane deployment. Its generated tests are exploratory evidence rather than the versioned suite's hidden checks.

The Windows Brilliance pilot uses an explicit `brilliance_root` model registration with a `.rad` file, a pinned ROCm lane with a physical PCI address, a context budget and a VRAM budget. Set `spec_type = "draft-dflash"` for adaptive drafting or omit it to disable both DFlash2 and prompt-lookup drafts. The managed profile uses one sequence, an int8 KV cache and the host RAM n-gram table. Startup checks the effective profile settings and VRAM residency. The existing server registry, lane reservations and Coding Agent telemetry track the managed process and turns.

Run `python evaluations/star-odyssey-v1/run_combat_pilot.py --reasoning off` against a Studio service with the three model registrations. The pilot fixes the harness, prompt, 64K window and reasoning policy across all selected arms and uses a 36-step cap and 15-minute watchdog for each session. Its shared prompt is the original GGUF pilot prompt, versioned in `suite.json`.

From the repository root, `python evaluations/star-odyssey-v1/report.py` verifies case IDs and weights. Once a trusted grader supplies records, `python evaluations/star-odyssey-v1/report.py results.jsonl --output report.json` generates the comparison data. Each input line needs `suite`, `arm`, `case`, `attempt`, and `status`. A graded line includes `studio_session_id`, a nonempty `studio_run_ids` array, and `checks` keyed by the manifest's criteria. Each check supplies integer `passed` and `total` assertion counts. `elapsed_seconds` is optional. An unscored line includes a `reason`. Scores must come from the grader rather than from the model's self-assessment.
