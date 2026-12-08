"""Agent Skills: which skill belongs to which agent, which are mandatory, and
how the session is kept from loading anything else.

Mechanism (Claude Agent SDK docs, "Extend agents with skills" and "Use Claude
Code features in the SDK"; checked against ``claude-agent-sdk`` 0.2.190,
``_internal/transport/subprocess_cli.py::_apply_skills_defaults``):

* a skill is a directory with a ``SKILL.md`` (YAML frontmatter ``name`` /
  ``description``) under ``<cwd>/.claude/skills/``; there is no programmatic
  registration;
* skills are discovered only when ``setting_sources`` includes ``"project"``
  (or ``"user"``, which this system never passes);
* ``ClaudeAgentOptions.skills=[names]`` limits one session to those skills:
  the model is not shown the others and the Skill tool rejects them;
* because ``tools`` is set explicitly, ``"Skill"`` must be in it. It is the
  only built-in tool in an agent's context;
* a skill's supporting files are read with ``Read`` / ``Bash``, which no
  agent has, so every skill here is ONE self-contained ``SKILL.md``;
* the ``"project"`` source also loads ``<cwd>/.claude/settings.json`` and
  CLAUDE.md from ``<cwd>`` **and every directory above it**. The sessions
  therefore run in a dedicated directory (``agent_workspace/``), and
  ``isolation_problems`` refuses to start a session when any directory above
  it holds an instruction file. ``~/.claude/CLAUDE.md`` and ``~/.claude/
  rules`` belong to the ``"user"`` source, which is not loaded, and are
  additionally excluded by the ``claudeMdExcludes`` patterns in the
  workspace's settings.json.

Loading a skill is a step the model decides to take. It is therefore
verified, twice: the ``PreToolUse`` hook refuses a domain tool whose skill
has not been loaded in the session (``TOOL_SKILL``), and the orchestrator
refuses a hand-off from a session that did not load the skills its role
requires (``required_for``), with one retry and then escalation.
"""

from __future__ import annotations

import fnmatch
import json
from pathlib import Path

from scm_agents.config import (
    AGENT_WORKSPACE, MITIGATION_PLANNER, RISK_ASSESSOR, SIGNAL_MONITOR, SINGLE_LLM,
)
from scm_agents.toolbox import (
    ASSESS_ORDER_RISK, DAYS_BETWEEN, DURATION_TO_DAYS, FIND_AFFECTED_ORDERS,
    GET_MITIGATION_OPTIONS, GET_STOCK_POSITION, LOOKUP_ORDER_SUPPLIER, LOOKUP_SHIPMENT_SUPPLIER,
    LOOKUP_SKU_PRIMARY_SUPPLIER, LOOKUP_SUPPLIER_PORT, READ_NOTICE, RESOLVE_ENTITY,
    SUBMIT_ACTION, SUM_DURATIONS,
)

SKILL_TOOL = "Skill"
SKILLS_DIR = AGENT_WORKSPACE / ".claude" / "skills"

READING_NOTICES = "scm-reading-notices"
RESOLVING_REFERENCES = "scm-resolving-references"
GROUNDING_DELAY = "scm-grounding-delay"
ESCALATION_POLICY = "scm-escalation-policy"
ASSESSING_RISK = "scm-assessing-risk"
PLANNING_MITIGATION = "scm-planning-mitigation"
ALL_SKILLS = (READING_NOTICES, RESOLVING_REFERENCES, GROUNDING_DELAY, ESCALATION_POLICY,
              ASSESSING_RISK, PLANNING_MITIGATION)

#: The skills each agent's sessions may load. Nothing else is visible to it.
ROLE_SKILLS: dict[str, tuple[str, ...]] = {
    SIGNAL_MONITOR: (READING_NOTICES, RESOLVING_REFERENCES, GROUNDING_DELAY, ESCALATION_POLICY),
    RISK_ASSESSOR: (ASSESSING_RISK, ESCALATION_POLICY),
    MITIGATION_PLANNER: (PLANNING_MITIGATION, ESCALATION_POLICY),
    SINGLE_LLM: ALL_SKILLS,
}
#: Skills a hand-off of (agent, phase) is worthless without.
REQUIRED_SKILLS: dict[tuple[str, str], tuple[str, ...]] = {
    (SIGNAL_MONITOR, "main"): (READING_NOTICES, GROUNDING_DELAY),
    (SIGNAL_MONITOR, "challenge_reply"): (READING_NOTICES,),
    (RISK_ASSESSOR, "main"): (ASSESSING_RISK,),
    (MITIGATION_PLANNER, "main"): (PLANNING_MITIGATION,),
    (MITIGATION_PLANNER, "commit"): (PLANNING_MITIGATION,),
    (SINGLE_LLM, "main"): (READING_NOTICES, GROUNDING_DELAY, ASSESSING_RISK,
                           PLANNING_MITIGATION),
}
#: Tool -> the skill that must be loaded in the session before it is called.
#: Every domain tool is gated. Not gated, on purpose: ``recall_confirmed_facts``
#: (context only, never evidence; its readers have no common skill) and
#: ``propose_plan`` (a declaration to the validator, single-LLM system only).
TOOL_SKILL: dict[str, str] = {
    READ_NOTICE: READING_NOTICES, GET_STOCK_POSITION: ASSESSING_RISK,
    RESOLVE_ENTITY: READING_NOTICES, FIND_AFFECTED_ORDERS: READING_NOTICES,
    LOOKUP_ORDER_SUPPLIER: RESOLVING_REFERENCES, LOOKUP_SHIPMENT_SUPPLIER: RESOLVING_REFERENCES,
    LOOKUP_SKU_PRIMARY_SUPPLIER: RESOLVING_REFERENCES, LOOKUP_SUPPLIER_PORT: RESOLVING_REFERENCES,
    DURATION_TO_DAYS: GROUNDING_DELAY, SUM_DURATIONS: GROUNDING_DELAY,
    DAYS_BETWEEN: GROUNDING_DELAY,
    ASSESS_ORDER_RISK: ASSESSING_RISK,
    GET_MITIGATION_OPTIONS: PLANNING_MITIGATION, SUBMIT_ACTION: PLANNING_MITIGATION,
}


def required_for(agent: str, phase: str, *, escalating: bool = False) -> tuple[str, ...]:
    """Skills a hand-off needs. An escalation needs the role's first skill
    (how to read its input) and the escalation policy: an agent that stops
    at an unknown entity never reaches the later steps' skills."""
    required = REQUIRED_SKILLS.get((agent, phase), ())
    return (*required[:1], ESCALATION_POLICY) if escalating else required


def skill_file(name: str, root: Path = SKILLS_DIR) -> Path:
    return root / name / "SKILL.md"


def frontmatter(name: str, root: Path = SKILLS_DIR) -> dict[str, str]:
    """``name`` / ``description`` of a skill (flat ``key: value`` lines)."""
    lines = skill_file(name, root).read_text(encoding="utf-8").splitlines()
    if not lines or lines[0].strip() != "---":
        raise ValueError(f"{name}: SKILL.md does not start with YAML frontmatter")
    end = lines.index("---", 1)
    return {k.strip(): v.strip() for k, _, v in (line.partition(":") for line in lines[1:end])}


#: Instruction files the ``project`` setting source would pull in from a
#: directory above the workspace.
_ANCESTOR_FILES = ("CLAUDE.md", "AGENTS.md")


def user_instruction_files(home: Path) -> list[Path]:
    """The user-level instruction files of this machine: ``~/.claude/
    CLAUDE.md`` and ``~/.claude/rules/**/*.md``."""
    folder = Path(home) / ".claude"
    rules = sorted((folder / "rules").rglob("*.md")) if (folder / "rules").is_dir() else []
    return [p for p in (folder / "CLAUDE.md", *rules) if p.is_file()]


def exclude_patterns(workspace: Path) -> list[str]:
    """``claudeMdExcludes`` of the workspace's settings.json (``[]`` when the
    file is missing or unreadable: then nothing is excluded)."""
    try:
        settings = json.loads((Path(workspace) / ".claude" / "settings.json").read_text("utf-8"))
        patterns = settings.get("claudeMdExcludes", [])
        return [p for p in patterns if isinstance(p, str)] if isinstance(patterns, list) else []
    except (OSError, ValueError, AttributeError):
        return []


def isolation_problems(workspace: Path = AGENT_WORKSPACE, home: Path | None = None) -> list[str]:
    """Reasons a session must not start: instruction files in a directory
    above the workspace (they would be loaded into every agent), a
    user-level instruction file that no ``claudeMdExcludes`` pattern of the
    workspace covers, or skills missing from the workspace. Fail closed;
    nothing is worked around.

    The user-level file is expected to exist on a developer's machine, so
    its existence is not the problem; the problem is its being kept out by
    nothing. Two things keep it out: ``setting_sources`` never includes
    ``"user"``, and the exclude patterns checked here (the documentation
    matches them against absolute paths). Whether it was in fact kept out is
    then checked against what the CLI reports it loaded
    (``sdk_runner.check_instruction_files``), which fails the run."""
    problems = []
    for parent in Path(workspace).resolve().parents:
        problems += [f"{parent / name} would be loaded into every agent session"
                     for name in _ANCESTOR_FILES if (parent / name).is_file()]
    patterns = exclude_patterns(Path(workspace))
    for path in user_instruction_files(Path.home() if home is None else home):
        if not any(fnmatch.fnmatch(str(path.resolve()), pattern) for pattern in patterns):
            problems.append(f"user-level instruction file {path} is not covered by any "
                            f"claudeMdExcludes pattern in the workspace's settings.json")
    problems += [f"skill {name} is missing from the workspace" for name in ALL_SKILLS
                 if not skill_file(name, Path(workspace) / ".claude" / "skills").is_file()]
    if not (Path(workspace) / "CLAUDE.md").is_file():
        problems.append("the workspace has no CLAUDE.md (operating conventions)")
    return problems
