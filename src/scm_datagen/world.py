"""Master data: suppliers (with hidden scenario roles), SKUs and supply links."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from scm_datagen import config as cfg

Row = dict[str, Any]
ACTIVE, ON_HOLD = "active", "on_hold"


def pick(rng: np.random.Generator, items: list[Any]) -> Any:
    """Uniform choice that keeps Python types intact."""
    return items[int(rng.integers(len(items)))]


def shuffled(rng: np.random.Generator, items: list[Any]) -> list[Any]:
    """A shuffled copy."""
    return [items[int(i)] for i in rng.permutation(len(items))]


def uniform_int(rng: np.random.Generator, bounds: tuple[int, int]) -> int:
    """Uniform integer on the closed interval ``bounds``."""
    return int(rng.integers(bounds[0], bounds[1] + 1))


def _spec(role: str, group: str, geo: tuple[str, str, str], status: str = ACTIVE,
          plan: str | None = None, scope: str | None = None, fault: str | None = None) -> Row:
    region, country, port = geo
    return {"role": role, "group": group, "region": region, "country": country, "port": port,
            "status": status, "plan": plan, "scope": scope, "fault": fault}


def _supplier_specs(rng: np.random.Generator) -> list[Row]:
    """One spec per supplier: where it sits and which scenario (if any) uses it.

    Geography keeps events apart: a struck port or region hosts only that
    event's suppliers, so no open order is in scope of two events.
    """
    general = shuffled(rng, cfg.GENERAL_PORTS)
    n_port_events = sum(cfg.N_PORT_EVENTS.values())
    port_geos = general[:n_port_events]
    idle_port_geos = general[n_port_events:n_port_events + cfg.N_IDLE_PORTS]
    shared_geos = general[n_port_events + cfg.N_IDLE_PORTS:]
    special = shuffled(rng, list(cfg.SPECIAL_REGIONS))
    n_region_events = sum(cfg.N_REGION_EVENTS.values())
    struck_regions, idle_region, quiet_region = (
        special[:n_region_events], special[n_region_events], special[n_region_events + 1])

    specs: list[Row] = []
    for plan, count in cfg.N_SINGLE_SUPPLIER.items():
        specs += [_spec("single", f"single-{plan}-{i}", pick(rng, shared_geos), plan=plan,
                        scope="supplier") for i in range(count)]
    specs += [_spec("fault_real", f"fault-{i}", pick(rng, shared_geos), scope="supplier",
                    fault=fault) for i, fault in enumerate(cfg.REAL_ENTITY_FAULTS)]
    specs += [_spec("ambiguous_pair", "ambiguous", pick(rng, shared_geos)) for _ in range(2)]

    plans = [p for p, n in cfg.N_PORT_EVENTS.items() for _ in range(n)]
    for plan, geo in zip(plans, port_geos):
        specs += [_spec("group", f"port-{geo[2]}", geo, plan=plan, scope="port")
                  for _ in range(uniform_int(rng, cfg.SUPPLIERS_PER_GROUP))]
    plans = [p for p, n in cfg.N_REGION_EVENTS.items() for _ in range(n)]
    for plan, region in zip(plans, struck_regions):
        ports = shuffled(rng, cfg.SPECIAL_REGIONS[region])
        for country, port in ports[:uniform_int(rng, cfg.SUPPLIERS_PER_GROUP)]:
            specs.append(_spec("group", f"region-{region}", (region, country, port),
                               plan=plan, scope="region"))

    quiet = [(quiet_region, c, p) for c, p in cfg.SPECIAL_REGIONS[quiet_region]]
    for i in range(cfg.N_BYSTANDER_SUPPLIERS):
        geo = quiet[i] if i < 2 else pick(rng, shared_geos)
        specs.append(_spec("bystander", f"bystander-{i}", geo))
    specs += [_spec("idle", f"idle-supplier-{i}", pick(rng, shared_geos), plan="no_exposure",
                    scope="supplier") for i in range(cfg.N_IDLE_SUPPLIERS)]
    for i, geo in enumerate(idle_port_geos):
        specs.append(_spec("idle", f"idle-port-{i}", geo, plan="no_exposure", scope="port",
                           status=ON_HOLD if i == 0 else ACTIVE))
    country, port = pick(rng, cfg.SPECIAL_REGIONS[idle_region])
    specs.append(_spec("idle", "idle-region", (idle_region, country, port),
                       plan="no_exposure", scope="region"))
    specs.append(_spec("spare", "spare-on-hold", pick(rng, shared_geos), status=ON_HOLD))
    return specs


def make_suppliers(rng: np.random.Generator) -> tuple[list[Row], list[str]]:
    """Suppliers in shuffled id order, plus the name roots left unused.

    Two pairs of suppliers share the first word of their name (different
    second word): the pair behind the ambiguous-name fault, and one scenario
    supplier with a bystander sibling.
    """
    specs = shuffled(rng, _supplier_specs(rng))
    roots = shuffled(rng, cfg.NAME_ROOTS)
    pair = [s for s in specs if s["role"] == "ambiguous_pair"]
    single = next(s for s in specs if s["role"] == "single")
    bystander = next(s for s in specs if s["role"] == "bystander")
    shared = {id(pair[1]): pair[0], id(bystander): single}

    suppliers: list[Row] = []
    for spec in specs:
        spec["root"] = roots.pop()
        spec["descriptor"] = pick(rng, cfg.NAME_DESCRIPTORS)
    for spec in specs:
        twin = shared.get(id(spec))
        if twin is not None:
            spec["root"] = twin["root"]
            others = [d for d in cfg.NAME_DESCRIPTORS
                      if d.split()[0] != twin["descriptor"].split()[0]]
            spec["descriptor"] = pick(rng, others)
    sibling_roots = {pair[0]["root"], single["root"]}
    for i, spec in enumerate(specs):
        lead = cfg.LEAD_MEDIAN_DAYS[spec["region"]] * rng.lognormal(0.0, cfg.LEAD_SIGMA)
        suppliers.append({
            "supplier_id": f"SUP-{i + 1:03d}",
            "name": f"{spec['root']} {spec['descriptor']} {cfg.COMPANY_SUFFIX[spec['country']]}",
            "region": spec["region"],
            "country": spec["country"],
            "primary_port": spec["port"],
            "lead_time_mean_days": round(float(lead), 1),
            "reliability_score": round(float(rng.beta(*cfg.RELIABILITY_BETA)), 3),
            "status": spec["status"],
            "_root": spec["root"],
            "_descriptor": spec["descriptor"],
            "_has_sibling": spec["root"] in sibling_roots,
            "_role": spec["role"],
            "_group": spec["group"],
            "_plan": spec["plan"],
            "_scope": spec["scope"],
            "_fault": spec["fault"],
            "_open_count": 0,
        })
    return suppliers, roots


def make_skus(rng: np.random.Generator) -> list[Row]:
    """SKU master: lognormal demand and cost, criticality-driven penalty."""
    categories = list(cfg.SKU_PARTS)
    levels = list(cfg.CRITICALITY_P)
    skus: list[Row] = []
    for i in range(cfg.N_SKUS):
        category = pick(rng, categories)
        cost = rng.lognormal(math.log(cfg.UNIT_COST_LOG_MEDIAN), cfg.UNIT_COST_SIGMA)
        cost = round(float(np.clip(cost, *cfg.UNIT_COST_CLIP)), 2)
        demand = rng.lognormal(math.log(cfg.DEMAND_LOG_MEDIAN), cfg.DEMAND_SIGMA)
        demand = round(float(np.clip(demand, *cfg.DEMAND_CLIP)), 1)
        criticality = levels[int(rng.choice(len(levels), p=list(cfg.CRITICALITY_P.values())))]
        letter, number = chr(65 + int(rng.integers(26))), int(rng.integers(100, 1000))
        penalty = cost * float(rng.uniform(*cfg.PENALTY_MULT[criticality]))
        skus.append({
            "sku_id": f"SKU-{i + 1:04d}",
            "name": f"{pick(rng, cfg.SKU_PARTS[category])} {letter}-{number}",
            "category": category,
            "unit_cost": cost,
            "daily_demand_mean": demand,
            "daily_demand_std": round(demand * float(rng.uniform(*cfg.DEMAND_CV_RANGE)), 1),
            "criticality": criticality,
            "stockout_penalty_per_unit": max(0.01, round(penalty, 2)),
        })
    return skus


def make_link(rng: np.random.Generator, sku: Row, supplier: Row,
              primary: Row | None = None, base_premium: float | None = None) -> Row:
    """One sku-supplier link. ``primary`` is the SKU's primary link (``None``
    when this link is the primary itself)."""
    lead = int(round(supplier["lead_time_mean_days"] * rng.lognormal(0.0, cfg.LINK_LEAD_SIGMA)))
    lead = max(cfg.MIN_LINK_LEAD_DAYS, lead)
    saved = int(round(lead * rng.uniform(*cfg.EXPEDITE_SAVED_SHARE)))
    premium_pct = round(float(rng.uniform(*cfg.EXPEDITE_PREMIUM_PCT)), 1)
    if primary is None:
        price = sku["unit_cost"] * float(rng.lognormal(0.0, cfg.PRIMARY_PRICE_SIGMA))
    else:
        if base_premium is None:
            base_premium = float(rng.uniform(*cfg.ALTERNATE_BASE_PREMIUM))
        faster = max(0.0, 1.0 - lead / primary["standard_lead_time_days"])
        price = primary["unit_price"] * (1.0 + base_premium + cfg.NEARSHORE_PREMIUM * faster)
        price = max(price, primary["unit_price"] + 0.01)
    return {
        "sku_id": sku["sku_id"],
        "supplier_id": supplier["supplier_id"],
        "unit_price": max(0.01, round(price, 2)),
        "standard_lead_time_days": lead,
        "expedite_days_saved": min(lead - 1, max(1, saved)),
        "expedite_premium_pct": premium_pct,
        "is_primary": int(primary is None),
    }


def make_links(rng: np.random.Generator, skus: list[Row],
               suppliers: list[Row]) -> dict[str, list[Row]]:
    """Primary link first, then 0-3 alternates drawn uniformly from the rest."""
    by_id = {s["supplier_id"]: s for s in suppliers}
    links: dict[str, list[Row]] = {}
    for sku in skus:
        others = [s for s in suppliers if s["supplier_id"] != sku["_primary"]]
        n_alt = int(rng.choice(len(cfg.ALTERNATE_COUNT_P), p=cfg.ALTERNATE_COUNT_P))
        chosen = [others[int(i)] for i in sorted(rng.choice(len(others), n_alt, replace=False))]
        primary = make_link(rng, sku, by_id[sku["_primary"]])
        links[sku["sku_id"]] = [primary] + [make_link(rng, sku, s, primary) for s in chosen]
    # Every supplier needs at least one link so that it has an order history.
    for sup in suppliers:
        linked = any(l["supplier_id"] == sup["supplier_id"] for ls in links.values() for l in ls)
        if not linked:
            sku = pick(rng, [s for s in skus if not s["_has_open_po"]])
            sku_links = links[sku["sku_id"]]
            sku_links.append(make_link(rng, sku, sup, sku_links[0]))
    return links
