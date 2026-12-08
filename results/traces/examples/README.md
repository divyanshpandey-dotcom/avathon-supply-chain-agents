# Example traces

Each trace is a `.jsonl` file (one event per line) with a rendered `.txt` beside it
(`.venv/bin/python -m scm_agents.trace <file>`).

## Live runs (real model, `claude-opus-5-5`, 2026-12-08)

Unedited copies of traces in `results/traces/`. `run_start` says `system = "agents"`. Cost is
the SDK's own estimate, read from each trace's `run_end` event.

| File | Path shown | What happens | Run id | Cost / time (measured) |
|---|---|---|---|---|
| `success_path_SCN-001_live` | Success | Region-wide delay of 13 days. Signal Monitor -> Risk Assessor -> Mitigation Planner; five at-risk orders; two actions auto-approved under the 4,100 threshold, three sent to the reviewer and approved; all five recorded. | `run-7408139a7fa1` | $0.41 / 76.1 s |
| `edge_path_SCN-008_escalation_live` | Edge case | The notice gives two unconfirmed, conflicting delays (27 and 15 days). The Signal Monitor escalates with reason `conflicting_delays`; no later agent runs and no action is taken. | `run-fb280b940e05` | $0.07 / 13.5 s |
| `failure_path_SCN-001_human_rejects_live` | Failure path | Same notice as the success path, reviewer policy `reject`. The three actions above the threshold are rejected at the checkpoint; the run records them as rejected, commits only the two auto-approved actions, and reports `PO-00419`, `PO-00425`, `PO-00461` as at-risk orders left without a recorded action. | `run-7cdf0b44ce90` | $0.51 / 76.1 s |

| `revision_path_heldout-SCN-031_live` | Validator catches a model error | Held-out notice. The Planner proposes `wait` for one order where `expedite` is cheaper; the plain-code validator rejects the plan (`not_cheapest_option`), the Planner revises once, the corrected plan passes and is committed. | `run-72f99a41d97e` | $0.39 / 72.8 s |

The reviewer in these runs is a scripted policy standing in for a person, and the trace labels
it so (`decided_by: scripted_policy`). Use `--interactive` to answer on the terminal.

## Scripted runs (no model)

`*_scripted` files come from `.venv/bin/python -m eval.example_traces`: scripted behaviours on a
fake SDK (`system = "agents_scripted"`). They exist because the revision loop and the challenge
loop has **never fired in a live run** and the revision loop fired only rarely, so a scripted
model is the way to show every message type. They show what the orchestrator, validator and trace do;
they say nothing about how a real model behaves.

| File | What it shows |
|---|---|
| `success_path_SCN-001_scripted` | every message type on a clean run |
| `revision_path_SCN-001_scripted` | planner misstates a cost, validator rejects, one revision, corrected plan passes |
| `edge_path_SCN-028_scripted` | wrong delay, Risk Assessor challenge, Signal Monitor revises |
