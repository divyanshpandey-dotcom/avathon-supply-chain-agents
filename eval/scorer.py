"""Score run results against the answer key.

Input: the ``RunResult`` JSON objects a system wrote (one per scenario) and
``eval/keys/<split>/answer_key.json``. Output: per-scenario detail and a
summary. Every ratio is reported as ``{"value", "n", "d"}`` so small
denominators stay visible.

Delivered vs claimed. A ``RunResult``'s top-level fields are what the system
**delivered**: only hand-offs that passed validation fill them (a rejected
signal delivers no entity, a rejected plan no recommendation). ``claimed``
holds what the agents said in their last hand-off of each stage, validated or
not. Every metric below is computed on delivered and is the headline;
``summary["claimed"]`` repeats the content metrics on what was claimed, so
the gap (work the validator threw away, rightly or wrongly) is visible.
Result files written before schema 2.0 have no ``claimed`` block; for those
the two are the same numbers.

Definitions:

* **entity / delay accuracy**: on valid (non-faulty) notices; the run's
  entity type+id, resp. delay in days, equals the key's. A run that
  escalated without extracting counts as wrong.
* **affected-order set match**: on valid notices; exact set equality.
* **at-risk precision / recall**: micro-averaged over (scenario, order)
  pairs of valid notices; a run with no risk assessment predicts none.
* **best-option accuracy**: over the key's at-risk orders only; correct when
  the recommended (option, supplier) equals the key's best option. An
  at-risk order with no recommendation counts as wrong.
* **outcome accuracy**: final outcome equals the expected outcome, all
  scenarios.
* **escalation precision / recall**: positive = the notice is faulty (key
  outcome ``escalate``); predicted positive = final outcome ``escalate``.
  ``reason accuracy``: among faulty notices the system escalated *itself*
  (not via the validator), the escalation code matches the key's reason.
* **validator catches**: runs the validator escalated, split into those
  where something the system had produced disagreed with the key (a real
  catch) and those where it did not (a false alarm).
* a scenario with no result file is ``missing`` and counts as wrong.
* **breakdowns** (``summary["breakdowns"]``): the notice-level metrics again
  per ``notice.wording`` (``shared`` patterns vs the split's own), per entity
  derivation (``direct`` name vs each reference kind, and all references
  together), and per ``notice.delay_format``; and per ``tests_rule`` tag,
  over the SKUs that carry the tag: is the at-risk label right, and (for
  at-risk SKUs) is the best option right. An order the run never assessed
  counts as a wrong label. With one or two cases per tag these are
  anecdotes, not rates (data card section 8).

Key fields read: ``scope.reference`` (``null`` or ``{"kind", "value"}``),
``notice.wording`` / ``style`` / ``delay_format`` / ``difficulty``,
``tests_rule`` per scenario and per SKU. Unknown extra fields are ignored and
every ``notice`` field is optional, so additive key changes do not break it.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

KEYS_DIR = Path(__file__).resolve().parent / "keys"

#: Key ``escalation_reason`` -> the escalation code agents use.
REASON_TO_CODE = {
    "missing_delay": "no_delay_stated",
    "contradictory_delay": "conflicting_delays",
    "unknown_supplier": "unknown_entity",
    "ambiguous_supplier": "ambiguous_entity",
}


def load_key(split: str, keys_dir: Path = KEYS_DIR) -> dict[str, Any]:
    with open(keys_dir / split / "answer_key.json", encoding="utf-8") as handle:
        return json.load(handle)


def ratio(n: int, d: int) -> dict[str, Any]:
    return {"value": round(n / d, 4) if d else None, "n": n, "d": d}


def score_scenario(key: dict[str, Any], run: dict[str, Any] | None) -> dict[str, Any]:
    """Per-scenario detail of what the run DELIVERED. ``run`` is a RunResult
    dict or ``None`` (missing). Whether a validator escalation was a real
    catch is judged on what the run CLAIMED (what the validator saw)."""
    detail = _score_reading(key, run)
    if detail.get("validator_catch") and run and run.get("claimed"):
        detail["validator_catch"] = _score_reading(key, claimed_view(run))["validator_catch"]
    return detail


def _score_reading(key: dict[str, Any], run: dict[str, Any] | None) -> dict[str, Any]:
    expected = key["expected_outcome"]
    faulty = expected == "escalate"
    scope = key["scope"]
    key_affected = set(key["affected_po_ids"])
    key_at_risk = {s["po_id"] for s in key["skus"] if s["at_risk"]}
    key_best = {s["po_id"]: (s["best_option"]["option"], s["best_option"]["supplier_id"])
                for s in key["skus"] if s["at_risk"]}
    run = run or {}
    escalation = run.get("escalation") or {}
    pred_at_risk = set(run.get("at_risk_po_ids") or [])
    pred_best = {r["po_id"]: (r["option"], r["supplier_id"])
                 for r in run.get("recommendations") or []}
    notice = key.get("notice") or {}
    reference = scope.get("reference") or None
    assessed = run.get("at_risk_po_ids") is not None
    detail: dict[str, Any] = {
        "scenario_id": key["scenario_id"], "event_id": key["event_id"],
        "category": key.get("category"), "difficulty": notice.get("difficulty"),
        "wording": notice.get("wording"), "style": notice.get("style"),
        "delay_format": notice.get("delay_format"),
        "reference_kind": reference["kind"] if reference else None,
        "predicted_reference": run.get("entity_reference"),
        "tests_rule": list(key.get("tests_rule") or []),
        "skus": [{
            "po_id": s["po_id"], "tests_rule": list(s.get("tests_rule") or []),
            "at_risk_expected": s["at_risk"],
            "label_correct": assessed and (s["po_id"] in pred_at_risk) == s["at_risk"],
            "best_option_expected": list(key_best[s["po_id"]]) if s["at_risk"] else None,
            "best_option_correct": (pred_best.get(s["po_id"]) == key_best[s["po_id"]]
                                    if s["at_risk"] else None),
        } for s in key["skus"]],
        "missing": not run, "faulty_notice": faulty,
        "expected_outcome": expected, "outcome": run.get("outcome"),
        "proposed_outcome": run.get("proposed_outcome"),
        "outcome_correct": run.get("outcome") == expected,
        "escalated": run.get("outcome") == "escalate",
        "escalation_source": escalation.get("source"), "escalation_code": escalation.get("code"),
        "expected_escalation_code": REASON_TO_CODE.get(key.get("escalation_reason") or ""),
        "validator_failed_stages": [r["stage"] for r in run.get("validation") or [] if not r["passed"]],
        "validator_findings": [f["code"] for r in run.get("validation") or []
                               for f in r["findings"] if f["level"] == "error"],
        "cost_usd": run.get("total_cost_usd") or 0.0, "wall_clock_s": run.get("wall_clock_s") or 0.0,
        "error": run.get("error"), "run_id": run.get("run_id"),
        "unresolved_po_ids": run.get("unresolved_po_ids") or [],
        "interactions": run.get("interactions") or {},
        "decided_by": sorted({(a.get("approval") or {}).get("decided_by") or "unrecorded"
                              for a in run.get("actions") or []}),
    }
    if not faulty:
        entity_ok = (run.get("entity_type"), run.get("entity_id")) == (
            scope["entity_type"], scope["entity_id"])
        delay_ok = run.get("delay_days") is not None and run.get("delay_days") == scope["delay_days"]
        affected = run.get("affected_po_ids")
        affected_ok = affected is not None and set(affected) == key_affected
        detail.update(
            entity_correct=entity_ok, delay_correct=delay_ok, affected_set_match=affected_ok,
            predicted_entity=[run.get("entity_type"), run.get("entity_id")],
            expected_entity=[scope["entity_type"], scope["entity_id"]],
            predicted_delay=run.get("delay_days"), expected_delay=scope["delay_days"],
            at_risk_tp=len(pred_at_risk & key_at_risk), at_risk_fp=len(pred_at_risk - key_at_risk),
            at_risk_fn=len(key_at_risk - pred_at_risk),
            best_option_n=len(key_best),
            best_option_correct=sum(pred_best.get(po) == best for po, best in key_best.items()))
        content_wrong = not (entity_ok and delay_ok and affected_ok) or (
            run.get("at_risk_po_ids") is not None and pred_at_risk != key_at_risk) or any(
            po in key_best and pred_best[po] != key_best[po] for po in pred_best) or bool(
            set(pred_best) - set(key_best))
    else:
        content_wrong = True      # a faulty notice: any escalation of it is right
    if escalation.get("source") == "validator":
        detail["validator_catch"] = "real_error" if content_wrong else "false_alarm"
    return detail


def claimed_view(run: dict[str, Any] | None) -> dict[str, Any] | None:
    """The run with its ``claimed`` reading in place of the delivered one."""
    if not run or not run.get("claimed"):
        return run
    return {**run, **run["claimed"]}


CONTENT_METRICS = ("entity_accuracy", "delay_accuracy", "affected_set_match",
                   "at_risk_precision", "at_risk_recall", "best_option_accuracy")


def content_metrics(details: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [d for d in details if not d["faulty_notice"]]
    tp = sum(d["at_risk_tp"] for d in valid)
    fp = sum(d["at_risk_fp"] for d in valid)
    fn = sum(d["at_risk_fn"] for d in valid)
    return {
        "entity_accuracy": ratio(sum(d["entity_correct"] for d in valid), len(valid)),
        "delay_accuracy": ratio(sum(d["delay_correct"] for d in valid), len(valid)),
        "affected_set_match": ratio(sum(d["affected_set_match"] for d in valid), len(valid)),
        "at_risk_precision": ratio(tp, tp + fp),
        "at_risk_recall": ratio(tp, tp + fn),
        "best_option_accuracy": ratio(sum(d["best_option_correct"] for d in valid),
                                      sum(d["best_option_n"] for d in valid)),
    }


def _group_metrics(group: list[dict[str, Any]]) -> dict[str, Any]:
    """Notice-level metrics of one slice of scenarios."""
    valid = [d for d in group if not d["faulty_notice"]]
    return {
        "n_scenarios": len(group),
        "outcome_accuracy": ratio(sum(d["outcome_correct"] for d in group), len(group)),
        "entity_accuracy": ratio(sum(d["entity_correct"] for d in valid), len(valid)),
        "delay_accuracy": ratio(sum(d["delay_correct"] for d in valid), len(valid)),
        "affected_set_match": ratio(sum(d["affected_set_match"] for d in valid), len(valid)),
        "escalated": sum(d["escalated"] for d in group),
    }


def breakdowns(details: list[dict[str, Any]]) -> dict[str, Any]:
    def by(label_of) -> dict[str, Any]:
        groups: dict[str, list] = {}
        for d in details:
            for label in label_of(d):
                groups.setdefault(label, []).append(d)
        return {label: _group_metrics(groups[label]) for label in sorted(groups)}

    def derivation(d: dict[str, Any]) -> list[str]:
        kind = d.get("reference_kind")
        return ["reference (all kinds)", f"reference: {kind}"] if kind else ["direct name"]

    rules: dict[str, dict[str, int]] = {}
    for d in details:
        for sku in d.get("skus") or []:
            for tag in sku["tests_rule"]:
                row = rules.setdefault(tag, Counter())
                row["skus"] += 1
                row["label_correct"] += bool(sku["label_correct"])
                if sku["best_option_correct"] is not None:
                    row["at_risk"] += 1
                    row["best_correct"] += bool(sku["best_option_correct"])
    return {
        "by_wording": by(lambda d: [str(d.get("wording"))]),
        "by_entity_derivation": by(derivation),
        "by_delay_format": by(lambda d: [str(d.get("delay_format"))]),
        "by_tests_rule": {tag: {
            "at_risk_label": ratio(row["label_correct"], row["skus"]),
            "best_option": ratio(row["best_correct"], row["at_risk"])}
            for tag, row in sorted(rules.items())},
    }


def summarise(details: list[dict[str, Any]], runs: list[dict[str, Any]],
              claimed: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    valid = [d for d in details if not d["faulty_notice"]]
    faulty = [d for d in details if d["faulty_notice"]]
    tp = sum(d["at_risk_tp"] for d in valid)
    fp = sum(d["at_risk_fp"] for d in valid)
    fn = sum(d["at_risk_fn"] for d in valid)
    escalated = [d for d in details if d["escalated"]]
    self_escalated_faulty = [d for d in faulty if d["escalated"]
                             and d["escalation_source"] != "validator"]
    by_outcome: dict[str, dict[str, Any]] = {}
    for label in sorted({d["expected_outcome"] for d in details}):
        group = [d for d in details if d["expected_outcome"] == label]
        by_outcome[label] = ratio(sum(d["outcome_correct"] for d in group), len(group))
    catches = [d for d in details if d.get("validator_catch")]
    usage: dict[str, Counter] = {}
    for run in runs:
        for u in run.get("usage") or []:
            c = usage.setdefault(u["agent"], Counter())
            for name in ("sessions", "num_turns", "tool_calls", "input_tokens", "output_tokens",
                         "cache_creation_input_tokens", "cache_read_input_tokens", "cost_usd",
                         "wall_clock_s"):
                c[name] += u.get(name) or 0
    return {
        "n_scenarios": len(details),
        "n_missing": sum(d["missing"] for d in details),
        "n_errors": sum(bool(d["error"]) for d in details),
        "entity_accuracy": ratio(sum(d["entity_correct"] for d in valid), len(valid)),
        "delay_accuracy": ratio(sum(d["delay_correct"] for d in valid), len(valid)),
        "affected_set_match": ratio(sum(d["affected_set_match"] for d in valid), len(valid)),
        "at_risk_precision": ratio(tp, tp + fp),
        "at_risk_recall": ratio(tp, tp + fn),
        "best_option_accuracy": ratio(sum(d["best_option_correct"] for d in valid),
                                      sum(d["best_option_n"] for d in valid)),
        "outcome_accuracy": ratio(sum(d["outcome_correct"] for d in details), len(details)),
        "outcome_accuracy_by_expected": by_outcome,
        "escalation_precision": ratio(sum(d["faulty_notice"] for d in escalated), len(escalated)),
        "escalation_recall": ratio(sum(d["escalated"] for d in faulty), len(faulty)),
        "escalation_reason_accuracy": ratio(
            sum(d["escalation_code"] == d["expected_escalation_code"] for d in self_escalated_faulty),
            len(self_escalated_faulty)),
        "validator_catches": {
            "runs_escalated_by_validator": len(catches),
            "real_errors": sum(d["validator_catch"] == "real_error" for d in catches),
            "false_alarms": sum(d["validator_catch"] == "false_alarm" for d in catches),
            "finding_codes": dict(Counter(c for d in catches for c in d["validator_findings"])),
        },
        "cost_usd_total": round(sum(d["cost_usd"] for d in details), 4),
        "wall_clock_s_total": round(sum(d["wall_clock_s"] for d in details), 2),
        "usage_by_agent": {a: {k: round(v, 4) for k, v in c.items()} for a, c in usage.items()},
        "breakdowns": breakdowns(details),
        "claimed": content_metrics(claimed if claimed is not None else details),
        "interactions": {
            "runs_with_a_revision": sum(any((d["interactions"].get("revision_rounds") or {}).values())
                                        for d in details),
            "runs_with_a_challenge": sum(bool(d["interactions"].get("challenges")) for d in details),
            "challenge_resolutions": dict(Counter(
                d["interactions"]["challenge_resolution"] for d in details
                if d["interactions"].get("challenge_resolution"))),
            "skill_retries": sum(d["interactions"].get("skill_retries") or 0 for d in details),
            "transient_retries": sum(d["interactions"].get("transient_retries") or 0
                                     for d in details),
            "runs_with_unresolved_orders": sum(bool(d["unresolved_po_ids"]) for d in details),
        },
        "actions_decided_by": dict(Counter(
            (a.get("approval") or {}).get("decided_by") or "unrecorded"
            for run in runs for a in run.get("actions") or [])),
    }


def score(runs: list[dict[str, Any]], key: dict[str, Any],
          scenario_ids: set[str] | None = None) -> dict[str, Any]:
    """Score ``runs`` against ``key``. ``scenario_ids`` restricts the
    denominator (a partial run); by default every key scenario counts."""
    by_id = {r["scenario_id"]: r for r in runs}
    scenarios = [s for s in key["scenarios"]
                 if scenario_ids is None or s["scenario_id"] in scenario_ids]
    details = [score_scenario(s, by_id.get(s["scenario_id"])) for s in scenarios]
    claimed = [_score_reading(s, claimed_view(by_id.get(s["scenario_id"]))) for s in scenarios]
    used = [by_id[s["scenario_id"]] for s in scenarios if s["scenario_id"] in by_id]
    return {"split": key.get("meta", {}).get("split"),
            "summary": summarise(details, used, claimed), "scenarios": details}


def format_summary(name: str, summary: dict[str, Any]) -> str:
    def r(x: dict[str, Any]) -> str:
        return "n/a (0)" if x["value"] is None else f"{x['value']:.3f} ({x['n']}/{x['d']})"
    v = summary["validator_catches"]
    c = summary.get("claimed") or {}
    lines = [
        f"== {name}: {summary['n_scenarios']} scenarios, {summary['n_missing']} missing, "
        f"{summary['n_errors']} with errors",
        "  DELIVERED (hand-offs that passed validation; the headline):",
        f"  entity accuracy (valid notices)     {r(summary['entity_accuracy'])}",
        f"  delay accuracy (valid notices)      {r(summary['delay_accuracy'])}",
        f"  affected-order set match            {r(summary['affected_set_match'])}",
        f"  at-risk precision / recall          {r(summary['at_risk_precision'])} / "
        f"{r(summary['at_risk_recall'])}",
        f"  best-option accuracy (at-risk only) {r(summary['best_option_accuracy'])}",
        "  CLAIMED (last hand-off of each stage, validated or not): "
        + "  ".join(f"{k.replace('_accuracy', '').replace('_', ' ')} {r(c[k])}"
                    for k in CONTENT_METRICS if k in c),
        f"  outcome accuracy                    {r(summary['outcome_accuracy'])}",
        "    by expected outcome: " + ", ".join(
            f"{k} {r(x)}" for k, x in summary["outcome_accuracy_by_expected"].items()),
        f"  escalation precision / recall       {r(summary['escalation_precision'])} / "
        f"{r(summary['escalation_recall'])}   reason accuracy {r(summary['escalation_reason_accuracy'])}",
        f"  validator escalations               {v['runs_escalated_by_validator']} "
        f"(real errors {v['real_errors']}, false alarms {v['false_alarms']}) {v['finding_codes']}",
        f"  interactions                        {summary.get('interactions')}",
        f"  actions decided by                  {summary.get('actions_decided_by')}",
        f"  cost (SDK-reported) / wall clock    ${summary['cost_usd_total']:.4f} / "
        f"{summary['wall_clock_s_total']:.1f}s",
    ]
    for agent, u in summary["usage_by_agent"].items():
        lines.append(f"    {agent:<19} sessions={u.get('sessions', 0)} tool_calls={u.get('tool_calls', 0)} "
                     f"in={u.get('input_tokens', 0)} out={u.get('output_tokens', 0)} "
                     f"cost=${u.get('cost_usd', 0):.4f} wall={u.get('wall_clock_s', 0):.1f}s")
    b = summary.get("breakdowns") or {}
    for title, name in (("by notice wording", "by_wording"),
                        ("by entity derivation", "by_entity_derivation"),
                        ("by delay notation", "by_delay_format")):
        lines.append(f"  {title} (outcome | entity | delay; entity and delay on valid notices):")
        for label, g in (b.get(name) or {}).items():
            lines.append(f"    {label:<32} {r(g['outcome_accuracy'])} | {r(g['entity_accuracy'])} | "
                         f"{r(g['delay_accuracy'])}")
    lines.append("  by tests_rule tag (at-risk label | best option on at-risk SKUs):")
    for tag, g in (b.get("by_tests_rule") or {}).items():
        lines.append(f"    {tag:<32} {r(g['at_risk_label'])} | {r(g['best_option'])}")
    return "\n".join(lines)
