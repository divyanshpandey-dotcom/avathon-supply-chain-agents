"""Generate one dataset: database, scenario index and answer key."""

from __future__ import annotations

import functools
import json
from pathlib import Path
from typing import Any

import numpy as np

from scm_datagen import config as cfg
from scm_datagen.answer_key import build_answer_key
from scm_datagen.notices import write_notices
from scm_datagen.orders import (
    make_history,
    make_inventory,
    number_orders,
    open_order_rows,
    place_orders,
)
from scm_datagen.plan import assign_skus, plan_events
from scm_datagen.shortcuts import TemplateParser
from scm_datagen.storage import write_database
from scm_datagen.validate import report, validate
from scm_datagen.world import make_links, make_skus, make_suppliers

Row = dict[str, Any]
DB_NAME, SCENARIOS_NAME, KEY_NAME = "supply_chain.db", "scenarios.json", "answer_key.json"


def _dump(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def build_world(seed: int, family: str) -> tuple[dict[str, list[Row]], list[Row], Row]:
    """Tables, events (with their notices) and the steering record for
    ``seed``, with notices written in wording ``family``. Nothing is saved.

    Everything is drawn from one ``numpy.random.Generator``; there is no
    clock, network or hash-order dependence.
    """
    rng = np.random.default_rng(seed)
    suppliers, spare_roots = make_suppliers(rng)
    skus = make_skus(rng)
    events, pseudo_slots = plan_events(rng, suppliers, spare_roots)
    assessed = [s for e in events for s in e["slots"] if s["assessed"]]
    assign_skus(rng, skus, suppliers, assessed + pseudo_slots)
    links = make_links(rng, skus, suppliers)
    steering = place_orders(rng, events, pseudo_slots, links, suppliers)
    open_orders, on_hand = open_order_rows(rng, assessed + pseudo_slots, links)
    inventory = make_inventory(rng, skus, links, on_hand)
    history = make_history(rng, skus, links, suppliers)
    purchase_orders, shipments = number_orders(rng, open_orders + history)

    lookups: Row = {"orders": {}, "primary_skus": {}}
    for order, shipment in zip(purchase_orders, shipments):
        lookups["orders"].setdefault(order["supplier_id"], []).append(
            {"po_id": order["po_id"], "shipment_id": shipment["shipment_id"],
             "status": order["status"]})
    for sku in skus:
        lookups["primary_skus"].setdefault(links[sku["sku_id"]][0]["supplier_id"], []).append(
            (sku["sku_id"], sku["name"]))
    events = write_notices(rng, events, suppliers, family, lookups)

    tables = {
        "suppliers": suppliers,
        "skus": skus,
        "sku_suppliers": sorted((l for ls in links.values() for l in ls),
                                key=lambda l: (l["sku_id"], l["supplier_id"])),
        "inventory": inventory,
        "purchase_orders": purchase_orders,
        "shipments": shipments,
        "disruption_events": events,
    }
    return tables, events, steering


@functools.lru_cache(maxsize=1)
def dev_fitted_parser() -> TemplateParser:
    """The template parser fitted on the notices of the ``dev`` split (the
    same object on every call; it is not changed after fitting)."""
    family = "dev"
    _, events, _ = build_world(cfg.SPLIT_SEEDS[family], family)
    return TemplateParser().fit(events)


def generate(seed: int, data_dir: Path, key_dir: Path, split: str = "custom",
             check: bool = True, family: str | None = None) -> Row:
    """Write ``data_dir/supply_chain.db``, ``data_dir/scenarios.json`` and
    ``key_dir/answer_key.json`` for ``seed``; return the measured report.

    ``family`` is the notice wording family; it defaults to the split's own
    (``dev`` / ``heldout``) and to ``DEFAULT_NOTICE_FAMILY`` for any other
    split name. With ``check`` (the default) a dataset that misses its
    design raises ``DatasetDesignError`` after the files are written, so
    that a failing seed can still be inspected.
    """
    if family is None:
        family = split if split in cfg.NOTICE_FAMILIES else cfg.DEFAULT_NOTICE_FAMILY
    tables, events, steering = build_world(seed, family)
    data_dir.mkdir(parents=True, exist_ok=True)
    key_dir.mkdir(parents=True, exist_ok=True)
    db_path = data_dir / DB_NAME
    write_database(db_path, tables)

    key = build_answer_key(db_path, events, seed, split, family)
    by_id = {sc["scenario_id"]: sc["expected_outcome"] for sc in key["scenarios"]}
    steering["plan_mismatches"] = [e["scenario_id"] for e in events
                                   if by_id[e["scenario_id"]] != e["plan"]]
    in_sample = (seed, family) == (cfg.SPLIT_SEEDS["dev"], "dev")
    fitted_on = "dev split notices" + (" (in-sample: this dataset)" if in_sample else
                                       " (out-of-sample)")
    measured = report(db_path, key, steering, dev_fitted_parser(), fitted_on)
    measured["notices"]["family"] = family
    key["meta"]["report"] = measured
    _dump(key_dir / KEY_NAME, key)
    _dump(data_dir / SCENARIOS_NAME,
          [{"scenario_id": e["scenario_id"], "event_id": e["event_id"]} for e in events])
    if check:
        validate(measured)
    return {"split": split, "seed": seed, "generator_version": cfg.GENERATOR_VERSION,
            **measured}
