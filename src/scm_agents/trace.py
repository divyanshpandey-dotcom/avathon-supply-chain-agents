"""One JSON-lines trace file per run, and a human-readable rendering of it.

Every line is ``{"seq", "ts", "t_rel_s", "run_id", "type", "agent", "data"}``.
Event types:

``run_start`` / ``run_end``, ``agent_start`` / ``agent_end`` (usage, cost,
latency, skills loaded), ``session_init`` (tools, skills and model the SDK
actually loaded, credential source), ``session_context`` (per session,
before the first model turn: the instruction files and skills the CLI reports
in the model's context), ``isolation`` (once per run: credential source, the
skills / plugins / slash commands / agents / output style the CLI lists, the
instruction files it loaded, and whether the isolation check passed),
``assistant`` (text and tool-use blocks from the message
stream), ``tool_call`` / ``tool_result`` / ``tool_failure`` / ``tool_denied``
(SDK hooks), ``skill_requested`` / ``skill_loaded`` (hooks: which agent
loaded which skill, when, hash / length / short text of the Skill tool's
response and the hash of the SKILL.md on disk), ``skill_check`` (required skills vs loaded, per
hand-off), ``handoff`` (an ``AgentMessage`` envelope of any kind: signal,
risk, plan, commit, challenge, challenge_reply, revision_request),
``schema_error``, ``retry`` (transport fault or timeout), ``validation``
(with its revision round), ``declaration`` (single-LLM system), ``route``,
``approval_request`` (with the review packet) / ``approval_decision`` (the
``agent`` column names what decided: human_reviewer, scripted_policy,
auto_approval_rule or system), ``memory_read`` / ``memory_write`` /
``memory_write_refused``, ``action``, ``error``.

Paths inside a trace are never absolute.

Render with ``python -m scm_agents.trace <file.jsonl>``.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


class TraceWriter:
    """Append-only JSONL writer. ``path=None`` keeps events in memory only."""

    def __init__(self, run_id: str, path: Path | None = None) -> None:
        self.run_id = run_id
        self.path = path
        self.events: list[dict[str, Any]] = []
        self._t0 = time.monotonic()
        self._handle = None
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._handle = open(path, "w", encoding="utf-8")

    def emit(self, type_: str, agent: str | None = None, **data: Any) -> dict[str, Any]:
        event = {
            "seq": len(self.events) + 1,
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "t_rel_s": round(time.monotonic() - self._t0, 3),
            "run_id": self.run_id,
            "type": type_,
            "agent": agent,
            "data": data,
        }
        self.events.append(event)
        if self._handle is not None:
            self._handle.write(json.dumps(event, default=str) + "\n")
            self._handle.flush()
        return event

    def close(self) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None


def read_trace(path: str | Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _short(value: Any, limit: int = 600) -> str:
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    return text if len(text) <= limit else text[:limit] + f" ...[{len(text) - limit} more chars]"


def render(events: Iterable[dict[str, Any]], limit: int = 600) -> str:
    """Plain-text rendering of a trace, one block per event."""
    out: list[str] = []
    for e in events:
        d, who = e["data"], e.get("agent") or "-"
        head = f"[{e['seq']:>3} +{e['t_rel_s']:>7.2f}s] {who:<18} {e['type']}"
        t = e["type"]
        if t == "run_start":
            out.append(f"{head}\n      system={d.get('system')} split={d.get('split')} "
                       f"scenario={d.get('scenario_id')} event={d.get('event_id')} "
                       f"approval={d.get('approval_mode')} threshold={d.get('approval_threshold')}")
        elif t == "agent_start":
            out.append(f"{head}  model={d.get('model')} phase={d.get('phase')} "
                       f"tools={d.get('tools')}\n      prompt: {_short(d.get('prompt'), limit)}")
        elif t == "session_init":
            out.append(f"{head}  model={d.get('model')} tools_loaded={d.get('tools')} "
                       f"mcp={d.get('mcp_servers')}")
        elif t == "assistant":
            lines = [head]
            for block in d.get("blocks", []):
                if block["type"] == "text":
                    lines.append(f"      says: {_short(block['text'], limit)}")
                elif block["type"] == "thinking":
                    lines.append(f"      (thinking, {block.get('chars', 0)} chars)")
                elif block["type"] == "tool_use":
                    lines.append(f"      calls {block['name']} {_short(block['input'], limit)}")
            out.append("\n".join(lines))
        elif t in ("tool_call", "tool_denied"):
            out.append(f"{head}  {d.get('tool')} {_short(d.get('input'), limit)}"
                       + (f"\n      DENIED: {d.get('reason')}" if t == "tool_denied" else ""))
        elif t in ("tool_result", "tool_failure"):
            out.append(f"{head}  {d.get('tool')}\n      -> {_short(d.get('result', d.get('error')), limit)}")
        elif t == "handoff":
            m = d["message"]
            out.append(f"{head}  {m['sender']} -> {m['receiver']}  [{m['kind']}] "
                       f"status={m['payload'].get('status')}\n      {_short(m['payload'], limit * 2)}")
        elif t == "validation":
            r = d["report"]
            lines = [f"{head}  stage={r['stage']} round={r.get('round', 0)} passed={r['passed']}"]
            lines += [f"      {f['level'].upper()} {f['code']} ({f.get('subject')}): {f['message']}"
                      for f in r["findings"]]
            out.append("\n".join(lines))
        elif t == "agent_end":
            u = d.get("usage", {})
            out.append(f"{head}  result={d.get('result_subtype')} turns={u.get('num_turns')} "
                       f"tool_calls={u.get('tool_calls')} in={u.get('input_tokens')} "
                       f"out={u.get('output_tokens')} cache_read={u.get('cache_read_input_tokens')} "
                       f"cache_write={u.get('cache_creation_input_tokens')} "
                       f"cost=${u.get('cost_usd')} wall={u.get('wall_clock_s')}s"
                       + (f"\n      ERROR: {d.get('error')}" if d.get("error") else ""))
        elif t == "run_end":
            r = d.get("result", {})
            out.append(f"{head}\n      outcome={r.get('outcome')} proposed={r.get('proposed_outcome')} "
                       f"escalation={_short(r.get('escalation'), limit)}\n"
                       f"      entity={r.get('entity_type')}:{r.get('entity_id')} "
                       f"delay={r.get('delay_days')} affected={r.get('affected_po_ids')} "
                       f"at_risk={r.get('at_risk_po_ids')}\n"
                       f"      actions={_short(r.get('actions'), limit)}\n"
                       f"      cost=${r.get('total_cost_usd')} wall={r.get('wall_clock_s')}s")
        else:
            out.append(f"{head}  {_short(d, limit)}")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if not args:
        print("usage: python -m scm_agents.trace <trace.jsonl> [max-chars-per-field]")
        return 2
    limit = int(args[1]) if len(args) > 1 else 600
    print(render(read_trace(args[0]), limit))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
