"""Run configuration: models, caps, approval threshold, paths.

Everything a reviewer might want to change is here and nowhere else. Values
can be overridden from a TOML file (``--config``) or from CLI flags.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SIGNAL_MONITOR = "signal_monitor"
RISK_ASSESSOR = "risk_assessor"
MITIGATION_PLANNER = "mitigation_planner"
VALIDATOR = "validator"
HUMAN = "human_reviewer"
#: The checkpoint's other deciders. A decision is always traced under the name
#: of what actually made it; only ``HUMAN`` is a person.
SCRIPTED_POLICY = "scripted_policy"
AUTO_APPROVAL_RULE = "auto_approval_rule"
SYSTEM = "system"
ORCHESTRATOR = "orchestrator"
SINGLE_LLM = "single_llm"
#: Working directory of every agent session: the only place the SDK may load
#: project instructions (CLAUDE.md) and skills from. See ``workspace.py``.
AGENT_WORKSPACE = PROJECT_ROOT / "agent_workspace"
#: Human-confirmed facts carried across runs (``memory.py``).
MEMORY_DIR = PROJECT_ROOT / "memory"
AGENT_NAMES: tuple[str, ...] = (SIGNAL_MONITOR, RISK_ASSESSOR, MITIGATION_PLANNER)

#: Default model for every agent. The id is this project's own choice (the
#: challenge brief names no model); every live measurement quoted in the
#: README was taken with it. Per-agent overrides go in the TOML file; cheaper
#: models are a separate, not-yet-run experiment.
DEFAULT_MODEL = "claude-opus-5-5"

#: Default approval threshold, in the dataset's single currency: an action
#: whose ``action_cost`` (the money actually committed; the shortage penalty
#: is an estimate, not a spend) is above this pauses for a human.
#:
#: How it was chosen (not invented): ``python -m scm_agents.threshold --split
#: dev`` costs every candidate action (expedite + each active alternate) for
#: every open order in the dev database, using the database only, no answer
#: key. Measured 2026-12-08 on the dev database then on disk (generator
#: 2.2): 218 candidate actions, quartiles 1,693.23 / 4,099.18 / 10,346.08,
#: max 112,354.41. The distribution is heavily right-skewed, so a mean-based
#: limit would wave through almost everything. The default is the median
#: rounded to two significant figures: the costlier half of what the system
#: *could* propose goes to a human, the cheaper half does not, which keeps
#: review load bounded while every large commitment is seen. It is a policy
#: choice a real buyer would replace with their signing limit; re-run the
#: command whenever the data is regenerated.
DEFAULT_APPROVAL_THRESHOLD = 4100.0

#: Step caps. Derived, not measured: a Signal Monitor run needs one notice
#: read, one to three entity resolutions (affected name, plus names it wants
#: to rule out), at most one reference lookup, one order lookup and at most
#: two arithmetic calls (a sum whose parts need converting) = 8 calls; the
#: cap is twice that. The per-order agents need one call per order (two
#: if they also look at the stock position), so their cap scales with the
#: hand-off they receive: ``per_item x items + slack``.
SIGNAL_MAX_TOOL_CALLS = 16
PER_ITEM_TOOL_CALLS = 2
TOOL_CALL_SLACK = 4
#: ``max_turns`` handed to the SDK = tool-call cap + this many turns for the
#: final structured answer and one structured-output retry.
TURN_SLACK = 4

#: Wall-clock limit for one agent session, in seconds, NOT counting time a
#: human spends at the approval prompt. DERIVED from a measurement:
#:
#: * measured (``agent_end.usage.wall_clock_s`` in the five live traces
#:   ``results/traces/dev-SCN-{001,007,014,021,028}-agents-20261208T0654..0656*.jsonl``,
#:   model claude-opus-5-5, schema 2.0 with skills and the second reader):
#:   11 sessions, 5.96 s to 30.609 s; the slowest is the Mitigation Planner's
#:   planning session of SCN-001; the longest whole run took 70.954 s (four
#:   sessions, SCN-001);
#: * derived: limit = 3 x the slowest session = 91.8 s. The factor 3 is a
#:   judgement, not a measurement: 11 sessions are too few to estimate a
#:   tail, so the limit is put where one session has taken three times the
#:   slowest ever seen and longer than the longest whole run seen (70.954
#:   s), i.e. where it is more likely stuck than slow. It replaces the
#:   earlier 126 s (10 x 12.6 s from two runs of the schema-1.1 system).
#:   Re-derive when a full dev evaluation has been run.
MEASURED_SLOWEST_SESSION_S = 30.6
SESSION_TIMEOUT_FACTOR = 3
DEFAULT_SESSION_TIMEOUT_S = round(MEASURED_SLOWEST_SESSION_S * SESSION_TIMEOUT_FACTOR, 1)
#: The single-LLM system does in ONE session what the three agents do in
#: four on the success path (signal, risk, plan, commit), so its session
#: gets four times the per-session limit. Derived from the pipeline's shape;
#: the single-LLM system has never been run with a model, so this is not a
#: measurement of how long it takes.
SINGLE_LLM_SESSION_EQUIVALENTS = 4
#: Stages whose hand-off the validator can send back for revision.
REVISABLE_STAGES: tuple[str, ...] = ("signal", "risk", "plan")
#: Retries of a session that died of a transport fault (CLI connection or
#: process error, stream ended with no result, wall-clock timeout) BEFORE it
#: recorded any action or approval. One retry is a judgement, not a measured
#: failure rate: no transient failure was observed in the live dev runs, so
#: there is no rate to derive a count from. A session that already touched
#: the action ledger is never retried.
DEFAULT_TRANSIENT_RETRIES = 1


@dataclass(frozen=True)
class AgentConfig:
    """Per-agent settings."""

    model: str = DEFAULT_MODEL


@dataclass(frozen=True)
class RunConfig:
    """Settings for one run or one batch."""

    split: str = "dev"
    data_dir: Path = PROJECT_ROOT / "data"
    results_dir: Path = PROJECT_ROOT / "results"
    agents: dict[str, AgentConfig] = field(
        default_factory=lambda: {name: AgentConfig() for name in (*AGENT_NAMES, SINGLE_LLM)})
    approval_threshold: float = DEFAULT_APPROVAL_THRESHOLD
    #: ``interactive`` asks on the terminal; ``scripted`` records the request
    #: as pending and applies ``reviewer_policy`` (decided_by scripted_policy).
    approval_mode: str = "scripted"
    #: Scripted reviewer: ``approve`` | ``reject`` | ``override_wait``.
    reviewer_policy: str = "approve"
    #: Extra attempts after a hand-off fails schema validation.
    schema_retries: int = 1
    #: Times the validator's findings go back to the agent for a corrected
    #: hand-off before the case goes to a human. 1 = one bounded revision.
    revision_rounds: int = 1
    #: Times the Risk Assessor may dispute the signal; the Signal Monitor
    #: answers each once. A dispute left standing after that is escalated.
    challenge_rounds: int = 1
    #: Extra sessions when an agent hands off without having loaded a skill
    #: its role requires.
    skill_retries: int = 1
    transient_retries: int = DEFAULT_TRANSIENT_RETRIES
    session_timeout_s: float = DEFAULT_SESSION_TIMEOUT_S
    #: ``off``: no memory tool, nothing read or written (every scored
    #: evaluation). ``on``: agents may read human-confirmed facts, and an
    #: interactive human decision may add one (dev split only).
    memory_mode: str = "off"
    memory_file: Path = MEMORY_DIR / "confirmed_facts.jsonl"
    #: Set by ``eval/run_eval.py``; makes ``memory_mode = "on"`` an error.
    evaluation: bool = False
    #: Skip an agent that has nothing to decide (no orders / nothing at risk).
    skip_idle_agents: bool = True
    #: Per-session spend ceiling passed to the SDK; ``None`` = no ceiling.
    max_budget_usd: float | None = None
    #: Credentials. ``False`` (default): ``ANTHROPIC_API_KEY`` and
    #: ``ANTHROPIC_AUTH_TOKEN`` are removed from the environment the CLI
    #: child process inherits, so a key that happens to be exported cannot
    #: silently replace the logged-in subscription. ``True`` is the explicit
    #: opt-in to API-key billing (``use_api_key_from_env = true`` in the TOML
    #: file). Which source was used is recorded in the trace; never the key.
    use_api_key_from_env: bool = False

    def __post_init__(self) -> None:
        """Checked on every construction, ``dataclasses.replace`` included."""
        if self.approval_mode not in ("interactive", "scripted"):
            raise ValueError("approval_mode must be 'interactive' or 'scripted'")
        for key in ("schema_retries", "revision_rounds", "challenge_rounds", "skill_retries",
                    "transient_retries"):
            value = getattr(self, key)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{key} must be a whole number >= 0, got {value!r}")
        if not self.session_timeout_s > 0:
            raise ValueError(f"session_timeout_s must be > 0, got {self.session_timeout_s!r}")
        if self.memory_mode not in ("off", "on"):
            raise ValueError("memory_mode must be 'off' or 'on'")
        if self.evaluation and self.memory_mode != "off":
            raise ValueError("memory must be off in a scored evaluation run (memory_mode = 'off')")

    def model_for(self, agent: str) -> str:
        return self.agents.get(agent, AgentConfig()).model

    @property
    def database(self) -> Path:
        return self.data_dir / self.split / "supply_chain.db"

    @property
    def scenarios_file(self) -> Path:
        return self.data_dir / self.split / "scenarios.json"

    @property
    def trace_dir(self) -> Path:
        return self.results_dir / "traces"


def load_config(path: str | Path | None = None, **overrides: Any) -> RunConfig:
    """Defaults, then the TOML file, then keyword overrides (``None`` ignored).

    TOML shape::

        approval_threshold = 5000
        [agents.signal_monitor]
        model = "claude-opus-5-5"
    """
    cfg = RunConfig()
    data: dict[str, Any] = {}
    if path is not None:
        with open(path, "rb") as handle:
            data = tomllib.load(handle)
    known = {f.name for f in fields(RunConfig)}
    agents = dict(cfg.agents)
    for name, table in (data.pop("agents", {}) or {}).items():
        agents[name] = AgentConfig(**table)
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    merged = {**data, **{k: v for k, v in overrides.items() if v is not None}}
    for key in ("data_dir", "results_dir", "memory_file"):
        if key in merged:
            merged[key] = Path(merged[key])
    return replace(cfg, agents=agents, **merged)
