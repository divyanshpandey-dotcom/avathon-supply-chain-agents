# Decisions and future work

This file records the design decisions that were made on the owner's behalf while
the system was being built, the owner's ruling on each (given 2026-12-08), and the
work that follows from it. Refer to it before changing architecture, models, scope
or evaluation.

Status values: **Deferred** (agreed follow-up, not started), **Accepted** (stays as
built).

## Rulings that change or extend the build

### 1. Agent topology — Deferred

- **As built:** three separate Agent SDK sessions (Signal Monitor, Risk Assessor,
  Mitigation Planner) sequenced by a Python orchestrator.
- **Owner's input:** since the project uses the Agent SDK, use the SDK's native
  architecture: a lead agent that invokes subagents.
- **What the change involves:**
  - One lead session owns the run and delegates to three subagents defined through
    the SDK's `agents` option, each with its own prompt, tools, skills and model.
  - Typed hand-offs must be kept. The SDK returns a subagent's result to its parent
    as free text, so each subagent submits its hand-off through a strict,
    schema-checked tool and the lead reads the validated record.
  - Routing becomes the lead model's decision. Hooks and the plain-code validator
    must enforce the order and bounds that the Python orchestrator enforces today
    (signal before risk before plan, one revision, one challenge, step caps).
  - The human checkpoint, trace, skills, memory, scorer and baselines carry over.
  - The sequenced-sessions build remains useful as a comparison system.
- **Timing (owner, 2026-12-08):** keep as future work. The submission ships the
  sequenced-sessions build; the write-up describes lead agent + subagents as the
  next step and why the SDK's native pattern is the intended direction.

### 2. Default model — Deferred

- **As built:** `claude-opus-5-5` for every agent.
- **Owner's input:** good for the first pass. Once the agents reach high accuracy on
  this model, optimise for a smaller model.
- **First result (2026-12-08, measured):** with the Signal Monitor on `claude-haiku-5-5`, dev
  stays at 40/40 for `agents` ($4.22, was $7.17) and `hybrid` ($0.11, was $3.08). Not yet
  tried: Haiku on the Risk Assessor and Planner, and the Haiku configuration on held-out.
- **Follow-up:** after the development-set accuracy is acceptable, measure a smaller
  model per agent (Signal Monitor first) on the same scenarios, and report accuracy,
  cost and latency side by side. No smaller model is to be used before then.

### 4. Problem scope — Deferred

- **As built:** supplier-disruption response only.
- **Owner's input:** extend to demand forecasting or replenishment optimisation if
  time permits.
- **Follow-up:** only after the current scope is evaluated and written up. The
  assignment penalises shallow breadth, so any extension must stay inside the
  agentic track rather than become a second track.

## Rulings that confirm the build

### 5. Data source — Accepted

- **As built:** fully synthetic data from a seeded generator; no open dataset.
- **Owner's input:** yes, that is what the assignment asks for.

### 3, 6–13 — Accepted ("rest of them look good")

| # | Decision | As built |
|---|---|---|
| 3 | Live runs on the owner's login | Runs use the logged-in Claude subscription, no API key. Development-set runs approved; held-out needs a separate go-ahead. |
| 6 | Answer key design | Keys come from the same rule code the agents' tools call, so scoring measures notice reading, tool use and judgement rather than arithmetic. |
| 7 | Business conventions | Unknown supplier → escalate. Conflicting unconfirmed delays → escalate. Safety stock ignored. One open order per product. Demand taken at its average. |
| 8 | Cost model | Expedite premium, switching costs and stock-out penalty chosen so that no option dominates; each parameter justified in the data card. |
| 9 | Approval threshold | Median action cost on the development set, applied to action cost; a scripted reviewer stands in for the human in batch runs and is labelled as simulated. |
| 10 | Evaluation size and seeds | 40 scenarios per split; seeds chosen among those passing the generator's own checks, disclosed in the data card. |
| 11 | Held-out repair | Disclose what was known when prompts were written and patch, rather than rebuild a blind set. |
| 12 | Skills and memory design | Procedures live in per-agent skills; memory holds only human-confirmed facts and is reset for every scored run. |
| 13 | Loop bounds | One revision after a validator rejection and one challenge reply between agents, then escalate to a person. |

## Other follow-ups already identified

- Measure whether the Risk Assessor's second reading earns its cost (challenge rate,
  errors caught, correct signals made worse).
- Compare the full system against the Signal-Monitor-plus-code ablation and the
  single-LLM baseline on the development set, then once on held-out.
- Regenerate the success-path and failure-path example traces from live runs of the
  final architecture.
