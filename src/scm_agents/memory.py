"""Human-confirmed facts carried from one run to the next.

This is the project's own store, not the SDK's auto memory. The SDK's auto
memory lives under ``~/.claude/projects/<project>/memory/`` and is written by
the model itself with the built-in ``Write`` / ``Edit`` tools; both facts
break this system's rules (nothing from the user-level ``~/.claude``, no
built-in file tools in an agent's context, nothing remembered on an agent's
own say-so), so it is switched off for every session (``sdk_runner``) and
this file exists instead.

Rules, all enforced here in plain code:

* **Who writes.** Only ``remember`` writes, and it refuses anything but a
  decision record the checkpoint marked ``decided_by: "human"`` with the
  exact reviewer identity ``HUMAN_REVIEWER_ID``. A scripted
  policy, the auto-approval rule, a system refusal and every agent are
  refused (``MemoryWriteRefused``). No tool an agent can call writes here.
* **Provenance.** Every fact stores who confirmed it, in which run, for
  which event, by which decision and when. ``recall`` drops any stored line
  that lacks one of these, or whose ``confirmed_by`` is not exactly
  ``HUMAN_REVIEWER_ID``, and reports how many it dropped.
* **Evaluation isolation.** The store is ``off`` unless a run asks for it;
  ``load_config`` refuses ``memory_mode = "on"`` for an evaluation run, and
  ``remember`` refuses any split other than ``dev`` and any evaluation run,
  so nothing derived from the held-out split or from an answer key can be
  written. ``reset`` restores the checked-in initial state
  (``memory/initial_facts.jsonl``).
* **Audit.** Every read and write (and every refused write) is traced:
  ``memory_read`` / ``memory_write`` / ``memory_write_refused``.

What is stored (two kinds, nothing else):

``alias_confirmation``
    a reviewer approved or replaced an action in a run whose notice wrote the
    entity as ``key``; value: the entity it was resolved to.
``reviewer_override``
    a reviewer replaced the proposed option for a SKU; ``key`` is the SKU id,
    value: what was proposed and what the reviewer chose instead.

A remembered fact is context for an agent and for the next reviewer. It is
never evidence: the validator rejects a claim that cites a recall result
(``remembered_fact_not_evidence``); the entity must still come from
``resolve_entity`` or a lookup tool in the current run.
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from scm_agents.config import MEMORY_DIR

FACT_KINDS = ("alias_confirmation", "reviewer_override")
PROVENANCE_FIELDS = ("confirmed_by", "run_id", "event_id", "decision", "recorded_at")
INITIAL_STATE = MEMORY_DIR / "initial_facts.jsonl"
#: Splits whose runs may add a fact. Never the held-out split.
WRITABLE_SPLITS = ("dev",)
#: The one reviewer identity the checkpoint writes for a person at the
#: terminal (``approval.py``). Provenance is this exact value, in the decision
#: record and in the stored fact: "human", "humanoid-agent" or
#: "human:someone-else" is not it. (There is one reviewer identity because
#: there is no reviewer authentication yet; see README, production.)
HUMAN_REVIEWER_ID = "human:terminal"

Emit = Callable[..., Any]


class MemoryWriteRefused(PermissionError):
    """A write that the rules above do not allow."""


def key_of(text: str) -> str:
    return " ".join(str(text).casefold().split())


def has_provenance(fact: dict[str, Any]) -> bool:
    p = fact.get("provenance")
    return (isinstance(p, dict) and all(p.get(f) for f in PROVENANCE_FIELDS)
            and p["confirmed_by"] == HUMAN_REVIEWER_ID)


def read_facts(path: Path) -> list[dict[str, Any]]:
    if not Path(path).exists():
        return []
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def reset(path: Path, initial: Path = INITIAL_STATE) -> int:
    """Restore the checked-in initial state; returns the number of facts."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(initial, path)
    return len(read_facts(path))


class MemoryStore:
    """One run's view of the store."""

    def __init__(self, path: Path, *, mode: str, run_id: str, event_id: str, split: str,
                 evaluation: bool = False, emit: Emit | None = None) -> None:
        if evaluation and mode != "off":
            raise ValueError("memory must be off in a scored evaluation run")
        self.path, self.mode = Path(path), mode
        self.run_id, self.event_id, self.split, self.evaluation = run_id, event_id, split, evaluation
        self._emit = emit or (lambda *a, **k: None)

    @property
    def enabled(self) -> bool:
        return self.mode == "on"

    # --------------------------------------------------------------- read

    def recall(self, kind: str, key: str, *, agent: str | None = None) -> dict[str, Any]:
        """Facts of ``kind`` stored under ``key``; only those with complete
        provenance. Always traced."""
        if kind not in FACT_KINDS:
            raise ValueError(f"kind must be one of {FACT_KINDS}")
        stored = read_facts(self.path) if self.enabled else []
        wanted = [f for f in stored if f.get("kind") == kind and f.get("key") == key_of(key)]
        facts = [f for f in wanted if has_provenance(f)]
        result = {"kind": kind, "key": key_of(key), "facts": facts,
                  "dropped_without_provenance": len(wanted) - len(facts),
                  "memory": self.mode,
                  "note": "Context only. A remembered fact is not evidence: the entity must "
                          "still be established with this run's tools."}
        self._emit("memory_read", agent, kind=kind, key=key_of(key), mode=self.mode,
                   fact_ids=[f["fact_id"] for f in facts],
                   dropped_without_provenance=result["dropped_without_provenance"])
        return result

    # -------------------------------------------------------------- write

    def remember(self, kind: str, key: str, value: dict[str, Any],
                 decision: dict[str, Any]) -> dict[str, Any] | None:
        """Store one fact on the strength of a human decision record.
        Returns the fact, ``None`` when memory is off; raises
        ``MemoryWriteRefused`` (after tracing it) for anything not allowed."""
        if not self.enabled:
            return None
        reason = None
        if decision.get("decided_by") != "human":
            reason = (f"decided_by is {decision.get('decided_by')!r}; only a decision made by a "
                      f"human at the checkpoint may be remembered")
        elif decision.get("reviewer") != HUMAN_REVIEWER_ID:
            reason = (f"reviewer is {decision.get('reviewer')!r}; the decision record must "
                      f"carry the checkpoint's reviewer identity {HUMAN_REVIEWER_ID!r}")
        elif decision.get("decision") not in ("approved", "overridden"):
            reason = f"decision {decision.get('decision')!r} confirms nothing"
        elif self.evaluation:
            reason = "scored evaluation runs never write memory"
        elif self.split not in WRITABLE_SPLITS:
            reason = f"split {self.split!r} may not write memory (only {WRITABLE_SPLITS})"
        elif kind not in FACT_KINDS:
            reason = f"unknown fact kind {kind!r}"
        if reason:
            self._emit("memory_write_refused", None, kind=kind, key=key_of(key), reason=reason)
            raise MemoryWriteRefused(reason)
        stored = read_facts(self.path)
        same = next((f for f in stored if (f.get("kind"), f.get("key"), f.get("value")) == (
            kind, key_of(key), value) and f.get("provenance", {}).get("run_id") == self.run_id), None)
        if same is not None:        # several approvals in one run confirm the same thing once
            return same
        fact = {"fact_id": f"fact-{len(stored) + 1:04d}", "kind": kind, "key": key_of(key),
                "value": value,
                "provenance": {"confirmed_by": HUMAN_REVIEWER_ID,
                               "run_id": self.run_id, "event_id": self.event_id,
                               "decision": decision["decision"],
                               "recorded_at": datetime.now(timezone.utc).isoformat(
                                   timespec="seconds")}}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(fact) + "\n")
        self._emit("memory_write", None, fact=fact)
        return fact
