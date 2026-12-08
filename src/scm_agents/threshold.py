"""Print the distribution of candidate action costs in a split's database.

This is where the default approval threshold comes from (see
``scm_agents.config.DEFAULT_APPROVAL_THRESHOLD``). It uses the database only:
for every open purchase order, the expedite cost and the cost of each active
alternate supplier. Action costs do not depend on the delay, so no notice
and no answer key is needed.

    python -m scm_agents.threshold --split dev
"""

from __future__ import annotations

import argparse
import statistics

from scm.tools import SupplyChainTools

from scm_agents.config import DEFAULT_APPROVAL_THRESHOLD, load_config


def candidate_action_costs(database: str) -> dict[str, list[float]]:
    costs: dict[str, list[float]] = {"expedite": [], "alternate_supplier": []}
    with SupplyChainTools(database) as tools:
        for supplier in (e for e in tools.list_entities() if e["entity_type"] == "supplier"):
            for order in tools.find_affected_orders("supplier", supplier["entity_id"])["orders"]:
                options = tools.get_mitigation_options(
                    order["po_id"], "supplier", supplier["entity_id"], 0)["options"]
                for option in options:
                    if option["option"] in costs:
                        costs[option["option"]].append(option["action_cost"])
    return costs


def _quantiles(values: list[float]) -> str:
    if len(values) < 4:
        return f"n={len(values)} values={sorted(values)}"
    q1, q2, q3 = statistics.quantiles(values, n=4, method="inclusive")
    return (f"n={len(values)} min={min(values):,.2f} q1={q1:,.2f} median={q2:,.2f} "
            f"q3={q3:,.2f} max={max(values):,.2f}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", default="dev")
    args = parser.parse_args(argv)
    cfg = load_config(split=args.split)
    costs = candidate_action_costs(str(cfg.database))
    everything = costs["expedite"] + costs["alternate_supplier"]
    print(f"split={args.split} database=data/{args.split}/{cfg.database.name}")
    for name, values in (*costs.items(), ("all candidate actions", everything)):
        print(f"  {name:<22} {_quantiles(values)}")
    above = sum(v > DEFAULT_APPROVAL_THRESHOLD for v in everything)
    print(f"  default threshold {DEFAULT_APPROVAL_THRESHOLD:,.2f}: {above} of {len(everything)} "
          f"candidate actions ({above / max(1, len(everything)):.0%}) would need approval")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
