"""Scenario planning: which events exist, which open orders they touch, and how
far each affected SKU sits from the at-risk boundary. Nothing here is written
to the database; it only steers how orders and stock are generated.
"""

from __future__ import annotations

import numpy as np

from scm import logic
from scm_datagen import config as cfg
from scm_datagen.world import Row, pick, shuffled, uniform_int

RISK, SAFE = "risk", "safe"


def sample_margin(rng: np.random.Generator, label: str, delay: int, near: bool) -> int:
    """Signed margin in days: ``stockout - new_eta``.

    At-risk SKUs are never short by more than the delay, so each is safe
    with zero delay. ``near`` SKUs sit within ``NEAR_DAYS`` of the boundary
    (short by 1-2 days / 0-1 spare days); the rest get up to
    ``FAR_MARGIN_SHARE`` of the delay.
    """
    far = max(cfg.NEAR_DAYS + 1, round(cfg.FAR_MARGIN_SHARE * delay))
    if label == RISK:
        if near or delay <= cfg.NEAR_DAYS:
            return -uniform_int(rng, (1, min(cfg.NEAR_DAYS, delay)))
        return -uniform_int(rng, (cfg.NEAR_DAYS + 1, min(far, delay)))
    if near:
        return uniform_int(rng, (0, cfg.NEAR_DAYS - 1))
    return uniform_int(rng, (cfg.NEAR_DAYS, far))


def draw_delay(rng: np.random.Generator, event_type: str) -> int:
    """A delay uniform over the event type's range."""
    return uniform_int(rng, cfg.DELAY_RANGE[event_type])


def _slot(supplier: Row, assessed: bool) -> Row:
    supplier["_open_count"] += 1
    return {"supplier": supplier, "assessed": assessed, "label": SAFE, "delay": 0,
            "margin": 0, "target": None, "exact_on_hand": False,
            "shortage_shortened_by": 0,
            "engineered": None, "event_suppliers": []}


def _event(category: str, scope: str, entity_id: str | None, entity_name: str,
           members: list[Row], slots: list[Row], plan: str, fault: str | None = None) -> Row:
    return {"category": category, "scope_type": scope, "entity_id": entity_id,
            "entity_name": entity_name, "suppliers": [s["supplier_id"] for s in members],
            "slots": slots, "plan": plan, "fault": fault}


def near_miss_root(root: str) -> str:
    """A look-alike of ``root``: two adjacent middle letters transposed."""
    i = len(root) // 2
    while root[i] == root[i + 1]:
        i -= 1
    return root[:i] + root[i + 1] + root[i] + root[i + 2:]


def plan_events(rng: np.random.Generator, suppliers: list[Row],
                spare_roots: list[str]) -> tuple[list[Row], list[Row]]:
    """All events with their open-order slots, plus the bystander slots."""
    groups: dict[str, list[Row]] = {}
    for sup in suppliers:
        groups.setdefault(sup["_group"], []).append(sup)

    events: list[Row] = []
    bystanders: list[Row] = []
    for key, members in groups.items():
        first = members[0]
        role, scope, plan = first["_role"], first["_scope"], first["_plan"]
        if role == "single":
            slots = [_slot(first, True) for _ in range(uniform_int(rng, cfg.ORDERS_PER_SINGLE))]
            events.append(_event("single_supplier", "supplier", first["supplier_id"],
                                 first["name"], members, slots, plan))
        elif role == "group":
            slots = [_slot(s, True) for s in members
                     for _ in range(uniform_int(rng, cfg.ORDERS_PER_GROUP_SUPPLIER))]
            name = first["primary_port"] if scope == "port" else first["region"]
            events.append(_event("multi_supplier", scope, name, name, members, slots, plan))
        elif role == "fault_real":
            slots = [_slot(first, False)
                     for _ in range(uniform_int(rng, cfg.ORDERS_PER_GROUP_SUPPLIER))]
            bystanders += slots
            events.append(_event("data_fault", "supplier", first["supplier_id"], first["name"],
                                 members, slots, logic.ESCALATE, first["_fault"]))
        elif role == "idle":
            name = {"supplier": first["name"], "port": first["primary_port"],
                    "region": first["region"]}[scope]
            entity_id = first["supplier_id"] if scope == "supplier" else name
            events.append(_event("no_exposure", scope, entity_id, name, members, [],
                                 logic.NO_EXPOSURE))
        elif role == "ambiguous_pair":
            for sup in members:
                bystanders += [_slot(sup, False)
                               for _ in range(uniform_int(rng, cfg.ORDERS_PER_GROUP_SUPPLIER))]
            events.append(_event("data_fault", "supplier", None, first["_root"], [], [],
                                 logic.ESCALATE, "ambiguous_supplier"))
        elif role == "bystander":
            bystanders += [_slot(first, False)
                           for _ in range(uniform_int(rng, cfg.ORDERS_PER_BYSTANDER))]

    # Two notices about suppliers that are not in the supplier master: one
    # look-alike of a real supplier with open orders, one unrelated name.
    victim = pick(rng, [s for s in suppliers if s["_role"] == "single"
                        and not s["_has_sibling"]])
    suffixes = sorted(set(cfg.COMPANY_SUFFIX.values()))
    for root, near in ((near_miss_root(victim["_root"]), victim), (spare_roots[0], None)):
        descriptors = [d for d in cfg.NAME_DESCRIPTORS
                       if near is None or d != near["_descriptor"]]
        fake = f"{root} {pick(rng, descriptors)} {pick(rng, suffixes)}"
        event = _event("data_fault", "supplier", None, fake, [], [], logic.ESCALATE,
                       "unknown_supplier")
        event["near_miss_of"] = near["supplier_id"] if near else None
        events.append(event)

    _draw_delays(rng, events)
    for event in events:
        _label_slots(rng, event)
    for slot in bystanders:
        scope = pick(rng, list(cfg.EVENT_TYPES_BY_SCOPE))
        slot["delay"] = draw_delay(rng, pick(rng, cfg.EVENT_TYPES_BY_SCOPE[scope]))
        slot["label"] = RISK if rng.random() < cfg.P_PSEUDO_RISK else SAFE
    assessed = [s for e in events for s in e["slots"] if s["assessed"]]
    for group in (assessed, bystanders):
        for label in (RISK, SAFE):
            _set_margins(rng, [s for s in group if s["label"] == label])
    return events, bystanders


def _draw_delays(rng: np.random.Generator, events: list[Row]) -> None:
    """Event type and delay for every event.

    Types are dealt per scope from a shuffled, repeating deck of the types
    allowed for that scope, so every (scope, type) combination occurs in
    every dataset and the type is independent of the planned outcome.

    Delays are uniform over the type's range. To keep the delay length
    uninformative about the outcome in a sample of 14 + 14 scenarios, each
    monitor scenario is then matched to one mitigate scenario (of any scope
    and type) and takes its delay plus a symmetric shift
    (``TWIN_DELAY_SHIFT``), clipped to the monitor's own type range. The
    match shares neither scope nor type, and either side can be the longer.
    One mitigate event is given a brief delay (``BRIEF_MITIGATE_MAX_DELAY``).
    """
    for scope, types in cfg.EVENT_TYPES_BY_SCOPE.items():
        members = shuffled(rng, [e for e in events if e["scope_type"] == scope])
        deck: list[str] = []
        for event in members:
            if not deck:
                deck = shuffled(rng, types)
            event["event_type"] = deck.pop()
            event["delay_days"] = draw_delay(rng, event["event_type"])
    harmful = shuffled(rng, [e for e in events if e["plan"] == logic.MITIGATE])
    # One harmful event is brief, so that a part due within days can be short
    # by only a day or two (the case the expedite minimum-days rule decides).
    brief = next(e for e in harmful
                 if cfg.DELAY_RANGE[e["event_type"]][0] <= cfg.BRIEF_MITIGATE_MAX_DELAY)
    brief["delay_days"] = uniform_int(
        rng, (cfg.DELAY_RANGE[brief["event_type"]][0], cfg.BRIEF_MITIGATE_MAX_DELAY))
    harmless = shuffled(rng, [e for e in events if e["plan"] == logic.MONITOR])
    for event, twin in zip(harmful, harmless):
        low, high = cfg.DELAY_RANGE[twin["event_type"]]
        shift = uniform_int(rng, cfg.TWIN_DELAY_SHIFT)
        twin["delay_days"] = min(high, max(low, event["delay_days"] + shift))


def _set_margins(rng: np.random.Generator, slots: list[Row]) -> None:
    """Margins for slots of one label: a fixed share near the boundary."""
    n_near = round(cfg.NEAR_BOUNDARY_SHARE * len(slots))
    for n, slot in enumerate(shuffled(rng, slots)):
        slot["margin"] = sample_margin(rng, slot["label"], slot["delay"], n < n_near)


def _label_slots(rng: np.random.Generator, event: Row) -> None:
    """Decide which assessed slots of an event are at risk."""
    slots = [s for s in event["slots"] if s["assessed"]]
    if not slots:
        return
    n_risk = 0
    if event["plan"] == logic.MITIGATE:
        everything = rng.random() < cfg.P_ALL_AT_RISK
        n_risk = len(slots) if everything else uniform_int(rng, (1, len(slots)))
    for n, slot in enumerate(shuffled(rng, slots)):
        slot["label"] = RISK if n < n_risk else SAFE
        slot["delay"] = event["delay_days"]
        slot["event_suppliers"] = event["suppliers"]


def assign_skus(rng: np.random.Generator, skus: list[Row], suppliers: list[Row],
                slots: list[Row]) -> None:
    """Give every open-order slot a SKU, uniformly at random (no lean by
    criticality), and every remaining SKU a primary supplier."""
    pool = shuffled(rng, skus)
    for slot in slots:
        slot["sku"] = pool.pop()
        slot["sku"]["_primary"] = slot["supplier"]["supplier_id"]
        slot["sku"]["_has_open_po"] = True
    active = [s for s in suppliers if s["status"] == "active"]
    idle = [s for s in active if s["_open_count"] == 0]
    for n, sku in enumerate(pool):
        owner = idle[n] if n < len(idle) else pick(rng, active)
        sku["_primary"], sku["_has_open_po"] = owner["supplier_id"], False
