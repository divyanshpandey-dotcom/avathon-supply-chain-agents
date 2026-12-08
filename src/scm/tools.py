"""Database-backed supply-chain tools with JSON-serialisable inputs and outputs.

:class:`SupplyChainTools` is the whole public surface an agent needs. Every
method takes ids, strings and numbers and returns plain dicts / lists with ISO
dates, so each one wraps directly as an LLM tool. All arithmetic is delegated
to :mod:`scm.logic`; this module only reads SQLite (read-only) and applies the
scope rules.

Typical flow for one notice::

    tools = SupplyChainTools("data/dev/supply_chain.db")
    hit = tools.resolve_entity("Kestrel Bearings")          # name -> id
    tools.find_affected_orders(hit["entity_type"], hit["entity_id"])
    tools.assess_event(hit["entity_type"], hit["entity_id"], delay_days=9)
"""

from __future__ import annotations

import difflib
import re
import sqlite3
from datetime import date
from pathlib import Path
from typing import Any

from scm import logic
from scm.errors import (
    ScmError,
    InvalidDelayError,
    InvalidEntityTypeError,
    InvalidIdError,
    InvalidNameError,
    MissingShipmentError,
    MissingSupplyLinkError,
    OrderNotInScopeError,
    OrderNotOpenError,
    UnknownEntityError,
    UnknownEventError,
    UnknownOrderError,
    UnknownShipmentError,
    UnknownSkuError,
)

SUPPLIER, PORT, REGION = "supplier", "port", "region"
ENTITY_TYPES: tuple[str, ...] = (SUPPLIER, PORT, REGION)
MATCHED, AMBIGUOUS, UNKNOWN = "matched", "ambiguous", "unknown"
#: How ``resolve_entity`` matched: a supplier id, a supplier's whole name, the
#: leading words of a supplier's name only, or a port / region name.
MATCH_ID, MATCH_EXACT, MATCH_PREFIX, MATCH_PLACE = "id", "exact", "prefix", "place"

OPEN_PO_STATUS = "open"
ACTIVE_SUPPLIER_STATUS = "active"
REASON_ON_HOLD = "on_hold"
REASON_SAME_EVENT = "hit_by_same_event"

#: Legal-form tokens ignored at the end of a company name ("Co., Ltd.").
LEGAL_SUFFIX_TOKENS = frozenset(
    "co ltd kk jsc sdn bhd pte pt bv gmbh nv spa sl inc sa de cv pvt ltda sas sac sp z oo "
    "fze pty llc ag as plc corp".split())
#: Similarity above which an unmatched name is reported as a near miss.
NEAR_MISS_RATIO = 0.75
#: Longest delay a notice may state, in days. Reason: the planning horizon of
#: this dataset is weeks (generated event delays are 2-30 days, data card
#: section 4, and the longest link lead time is under 90 days); a "delay" of
#: more than a year is a cancelled or re-sourced order, i.e. a different
#: decision that a human must take, and unbounded values overflow date
#: arithmetic. One year is therefore a validity bound, not a tuned parameter.
MAX_DELAY_DAYS = 365
#: Kinds of reference a notice may use instead of a name (answer-key spelling).
REF_PO, REF_SHIPMENT, REF_SKU, REF_PORT_OF_SUPPLIER = (
    "po_reference", "shipment_reference", "sku_primary_supplier", "port_of_supplier")
REFERENCE_KINDS: tuple[str, ...] = (REF_PO, REF_SHIPMENT, REF_SKU, REF_PORT_OF_SUPPLIER)
_SCOPE_COLUMN = {SUPPLIER: "supplier_id", PORT: "primary_port", REGION: "region"}


def tokens(text: str) -> list[str]:
    """Case-folded word tokens; dots inside abbreviations are dropped."""
    folded = text.casefold().replace("&", " and ").replace(".", "")
    return re.findall(r"[a-z0-9]+", folded)


def company_core(name: str) -> list[str]:
    """Name tokens without a leading article or trailing legal-form tokens."""
    words = tokens(name)
    if words[:1] == ["the"]:
        words = words[1:]
    while len(words) > 1 and words[-1] in LEGAL_SUFFIX_TOKENS:
        words.pop()
    return words


def place_core(name: str, kind: str) -> list[str]:
    """Port / region name tokens without 'the', 'port of', 'port', 'region'."""
    words = tokens(name)
    if words[:1] == ["the"]:
        words = words[1:]
    if kind == PORT and words[:2] == ["port", "of"]:
        words = words[2:]
    if len(words) > 1 and words[-1] == kind:
        words.pop()
    return words


def _require_text(value: Any, what: str, error: type[Exception]) -> str:
    """``value`` as a stripped, non-empty string, or a typed error."""
    if not isinstance(value, str) or not value.strip():
        raise error(f"{what} must be a non-empty string, got {value!r}")
    return value.strip()


def to_delay_days(value: Any) -> int:
    """Whole days in ``0..MAX_DELAY_DAYS``; anything else is ``InvalidDelayError``.

    Wraps ``logic.to_whole_days`` and adds the upper bound, so absurd values
    (``10**12``, ``"1e400"``) come back as a typed error instead of an
    ``OverflowError`` from date arithmetic.
    """
    try:
        days = logic.to_whole_days(value)
    except InvalidDelayError:
        raise
    except (ArithmeticError, ValueError, MemoryError) as exc:
        raise InvalidDelayError(f"delay_days is not a usable number: {value!r}") from exc
    if days > MAX_DELAY_DAYS:
        raise InvalidDelayError(
            f"delay_days must be at most {MAX_DELAY_DAYS} days, got {value!r}; a longer "
            "stoppage is not a delay to plan around and needs a human decision")
    return days


HOURS_PER_DAY, DAYS_PER_WEEK = 24, 7


def _duration_parts(weeks: Any, days: Any, hours: Any) -> tuple[int, int, int, int]:
    """Validated ``(weeks, days, hours, total whole days)`` of one duration."""
    try:
        w, d, h = (logic.to_whole_days(weeks, "weeks"), logic.to_whole_days(days, "days"),
                   logic.to_whole_days(hours, "hours"))
    except InvalidDelayError:
        raise
    except (ArithmeticError, ValueError, MemoryError) as exc:
        raise InvalidDelayError(
            f"weeks / days / hours are not usable numbers: {weeks!r}, {days!r}, {hours!r}") from exc
    if w > MAX_DELAY_DAYS or d > MAX_DELAY_DAYS or h > MAX_DELAY_DAYS * HOURS_PER_DAY:
        raise InvalidDelayError(
            f"duration exceeds {MAX_DELAY_DAYS} days: {weeks!r} weeks, {days!r} days, {hours!r} hours")
    if h % HOURS_PER_DAY:
        # Delays are applied in whole days (data card section 6, assumption
        # 3). Rounding a part-day up or down is a business decision, not
        # arithmetic, and one day flips labels, so it is refused here.
        raise InvalidDelayError(
            f"{h} hours is not a whole number of days; delays are applied in whole days and "
            "this tool does not round. Escalate to a human instead of rounding yourself")
    return w, d, h, w * DAYS_PER_WEEK + d + h // HOURS_PER_DAY


def duration_to_days(weeks: Any = 0, days: Any = 0, hours: Any = 0) -> dict[str, Any]:
    """``weeks x 7 + days + hours / 24`` as whole days ("two weeks and six
    days" -> 20, "72 hours" -> 3).

    Exists so that a notice reader never multiplies or divides in its head.
    Every part must be a non-negative whole number, ``hours`` a multiple of
    24 (no rounding), and the total at most ``MAX_DELAY_DAYS``; otherwise
    ``InvalidDelayError``.
    """
    w, d, h, total = _duration_parts(weeks, days, hours)
    return {"weeks": w, "days": d, "hours": h, "total_days": to_delay_days(total)}


def sum_durations(durations: Any) -> dict[str, Any]:
    """Total of two or more durations that a notice says all count ("nine
    days at the plant plus a further four days in transit" -> 13).

    ``durations`` is a list of ``{"weeks", "days", "hours"}`` objects (missing
    keys are 0). Returns each part with its own ``total_days`` and the overall
    ``total_days``. Same validity rules as ``duration_to_days``.
    """
    if not isinstance(durations, (list, tuple)) or len(durations) < 2:
        raise InvalidDelayError("durations must be a list of at least two durations")
    parts = []
    for item in durations:
        if not isinstance(item, dict) or set(item) - {"weeks", "days", "hours"}:
            raise InvalidDelayError(
                f"each duration is an object with weeks / days / hours, got {item!r}")
        w, d, h, total = _duration_parts(item.get("weeks", 0), item.get("days", 0),
                                         item.get("hours", 0))
        parts.append({"weeks": w, "days": d, "hours": h, "total_days": total})
    return {"parts": parts, "total_days": to_delay_days(sum(p["total_days"] for p in parts))}


def days_between(start_date: Any, end_date: Any) -> dict[str, Any]:
    """Whole days from ``start_date`` to ``end_date`` (ISO ``YYYY-MM-DD``).

    For notices that give the delay as "was due 4 December, now 16 December".
    ``total_days`` is negative when the end is earlier; the caller decides
    what that means (it is not a delay). Bad dates raise ``InvalidDelayError``.
    """
    try:
        start, end = date.fromisoformat(str(start_date)), date.fromisoformat(str(end_date))
    except ValueError as exc:
        raise InvalidDelayError(
            f"dates must be ISO YYYY-MM-DD, got {start_date!r} and {end_date!r}") from exc
    return {"start_date": start.isoformat(), "end_date": end.isoformat(),
            "total_days": (end - start).days}


#: Keys of ``assess_order`` that describe risk (the rest describe options).
RISK_FIELDS: tuple[str, ...] = (
    "po_id", "sku_id", "supplier_id", "criticality", "quantity", "on_hand",
    "daily_demand_mean", "delay_days", "cover_days", "stockout_date", "current_eta",
    "new_eta", "at_risk", "days_short", "spare_days")
SEVERITY_NONE = "none"


def severity_of(at_risk: bool, criticality: str) -> str:
    """Severity of one delayed order: ``none`` when the stock lasts until the
    delayed delivery, otherwise the SKU's criticality class (low / medium /
    high). Criticality is the only business ranking of SKUs in the data, so
    it is used as is; ``days_short`` is reported next to it, not folded in."""
    return criticality if at_risk else SEVERITY_NONE


def selection_order(options: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Options best-first under rule 8 of the data card: lowest total cost,
    then earliest arrival, then expedite < alternate_supplier < wait, then
    lowest supplier id. The first item is ``scm.logic.best_option``'s choice.

    This order is NOT what ``get_mitigation_options`` returns: the tool lists
    the options unranked, and the choice is the planner's to make and
    justify. The validator and the code-only producers use this function."""
    return sorted(options, key=lambda o: (
        o["total_cost"], o["arrival_date"], logic.OPTION_ORDER.index(o["option"]),
        o["supplier_id"]))


class SupplyChainTools:
    """Read-only supply-chain queries and disruption assessment.

    ``database`` is a path to the SQLite file (opened read-only) or an open
    ``sqlite3.Connection``. ``as_of`` is the planning date (ISO string or
    ``date``); it defaults to the dataset's fixed simulation date.
    """

    def __init__(self, database: str | Path | sqlite3.Connection,
                 as_of: str | date = logic.SIM_DATE) -> None:
        self._owns = not isinstance(database, sqlite3.Connection)
        self._conn = (sqlite3.connect(f"file:{database}?mode=ro", uri=True)
                      if self._owns else database)
        self._as_of = logic.to_date(as_of, "as_of")

    def close(self) -> None:
        """Close the connection if this object opened it."""
        if self._owns:
            self._conn.close()

    def __enter__(self) -> "SupplyChainTools":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _rows(self, sql: str, params: tuple = ()) -> list[tuple]:
        return self._conn.execute(sql, params).fetchall()

    # ------------------------------------------------------------------
    # Notices
    # ------------------------------------------------------------------

    def list_event_ids(self) -> list[str]:
        """Ids of every disruption notice, in id order."""
        return [r[0] for r in self._rows(
            "SELECT event_id FROM disruption_events ORDER BY event_id")]

    def read_notice(self, event_id: str) -> dict[str, Any]:
        """The free text of one disruption notice.

        Returns ``event_id``, ``event_date``, ``source`` and ``notice_text``.
        The notice is the only place the affected entity and the delay are
        stated; nothing here is pre-parsed. Raises ``UnknownEventError``.
        """
        canonical = self._canonical_row_id(
            "disruption_events", "event_id", event_id, UnknownEventError, "event id")
        event_date, source, text = self._rows(
            "SELECT event_date, source, notice_text FROM disruption_events "
            "WHERE event_id = ?", (canonical,))[0]
        return {"event_id": canonical, "event_date": event_date, "source": source,
                "notice_text": text, "as_of": self._as_of.isoformat()}

    # ------------------------------------------------------------------
    # Entities
    # ------------------------------------------------------------------

    def _entities(self) -> list[dict[str, str]]:
        suppliers = self._rows("SELECT supplier_id, name FROM suppliers ORDER BY supplier_id")
        ports = self._rows("SELECT DISTINCT primary_port FROM suppliers ORDER BY 1")
        regions = self._rows("SELECT DISTINCT region FROM suppliers ORDER BY 1")
        return (
            [{"entity_type": SUPPLIER, "entity_id": i, "name": n} for i, n in suppliers]
            + [{"entity_type": PORT, "entity_id": p, "name": p} for (p,) in ports]
            + [{"entity_type": REGION, "entity_id": r, "name": r} for (r,) in regions]
        )

    def list_entities(self) -> list[dict[str, str]]:
        """Every supplier, port and region in the master data
        (``entity_type``, ``entity_id``, ``name``), suppliers first."""
        return self._entities()

    def resolve_entity(self, name: str, entity_type: str | None = None) -> dict[str, Any]:
        """Map a name as written in a notice to a supplier, port or region.

        Rule: matching is exact after normalisation, never fuzzy. Case,
        punctuation, ``&``/``and`` and a trailing legal form (``GmbH``,
        ``Co., Ltd.``) are ignored. A supplier also matches a shortened name
        made of its leading words (``Kestrel Bearings``, ``Kestrel``); ports
        and regions also match with ``Port of`` / ``port`` / ``region``
        around them; a supplier id (``SUP-007``) matches itself.

        Returns ``status``:

        * ``matched``: exactly one entity; ``entity_type``, ``entity_id`` and
          ``name`` are set.
        * ``ambiguous``: several entities fit (``candidates`` lists them);
          do not pick one, ask a human.
        * ``unknown``: nothing fits. ``similar_names`` lists look-alikes for
          the human reviewer only: a misspelt real supplier is costlier to
          miss than a false alarm, so an unmatched name is escalated, never
          silently mapped to the closest supplier.

        ``match_kind`` says HOW a match was made, so that a caller can tell a
        full name from a shortened one: ``id`` (a supplier id), ``exact``
        (the whole name, legal form aside), ``prefix`` (leading words of a
        supplier's name only; the validator accepts this only when the words
        that follow the query in the notice are consistent with the matched
        supplier's name) or ``place`` (a port or region). ``None`` when
        nothing or more than one entity matched.

        ``entity_type`` (supplier / port / region) restricts the search.
        """
        # A blank string is a legitimate "nothing to match" (status unknown,
        # pinned by tests/test_logic.py); only a non-string is a caller bug.
        if not isinstance(name, str):
            raise InvalidNameError(f"name must be a string, got {name!r}")
        if entity_type is not None:
            entity_type = self._check_type(entity_type)
        pool = [e for e in self._entities() if entity_type in (None, e["entity_type"])]
        exact: list[dict[str, str]] = []
        partial: list[dict[str, str]] = []
        company = company_core(name)
        kinds: dict[tuple[str, str], str] = {}
        for entity in pool:
            kind = entity["entity_type"]
            ident = (kind, entity["entity_id"])
            if kind == SUPPLIER:
                if tokens(name) == tokens(entity["entity_id"]):
                    exact.append(entity)
                    kinds[ident] = MATCH_ID
                    continue
                core = company_core(entity["name"])
                if company and company == core:
                    exact.append(entity)
                    kinds[ident] = MATCH_EXACT
                elif company and core[:len(company)] == company:
                    partial.append(entity)
                    kinds[ident] = MATCH_PREFIX
            elif place_core(name, kind) == place_core(entity["name"], kind):
                exact.append(entity)
                kinds[ident] = MATCH_PLACE
        hits = exact or partial
        result: dict[str, Any] = {
            "query": name, "status": UNKNOWN, "entity_type": None, "entity_id": None,
            "name": None, "match_kind": None, "candidates": [], "similar_names": [],
        }
        if len(hits) == 1:
            result.update(status=MATCHED, **hits[0],
                          match_kind=kinds[(hits[0]["entity_type"], hits[0]["entity_id"])])
        elif hits:
            result.update(status=AMBIGUOUS, candidates=hits)
        else:
            result["similar_names"] = self._similar(name, pool)
        return result

    @staticmethod
    def _similar(name: str, pool: list[dict[str, str]]) -> list[dict[str, str]]:
        scored = []
        for entity in pool:
            kind = entity["entity_type"]
            # Compare like with like: a place name loses its "Port of" /
            # "region" wrapper on both sides, a company its legal form.
            if kind == SUPPLIER:
                query_tokens, core = company_core(name), company_core(entity["name"])
            else:
                query_tokens, core = place_core(name, kind), place_core(entity["name"], kind)
            if not query_tokens or not core:
                continue
            query = " ".join(query_tokens)
            ratio = max(
                difflib.SequenceMatcher(None, query, " ".join(core)).ratio(),
                difflib.SequenceMatcher(None, query.split(" ")[0], core[0]).ratio(),
            )
            if ratio >= NEAR_MISS_RATIO:
                scored.append((-ratio, entity["entity_id"], entity))
        return [entity for _, _, entity in sorted(scored, key=lambda s: s[:2])]

    @staticmethod
    def _check_type(entity_type: Any) -> str:
        """Canonical (lower-case) entity type; case and blanks are ignored."""
        folded = entity_type.strip().casefold() if isinstance(entity_type, str) else None
        if folded not in ENTITY_TYPES:
            raise InvalidEntityTypeError(
                f"entity_type must be one of {ENTITY_TYPES}, got {entity_type!r}")
        return folded

    def _canonical_row_id(self, table: str, column: str, value: Any,
                          error: type[Exception], what: str) -> str:
        """Stored spelling of an id that matches ignoring case and blanks."""
        text = _require_text(value, what, InvalidIdError)
        rows = self._rows(
            f"SELECT {column} FROM {table} WHERE {column} = ? COLLATE NOCASE", (text,))
        if not rows:
            raise error(f"no {what} {value!r}")
        return rows[0][0]

    def record_ids(self, reference_kind: str) -> list[str]:
        """Every id a reference of ``reference_kind`` could name, in id order
        (PO ids, shipment ids, SKU ids, or supplier ids for a port reference)."""
        table, column = {REF_PO: ("purchase_orders", "po_id"), REF_SHIPMENT: ("shipments", "shipment_id"),
                         REF_SKU: ("skus", "sku_id"),
                         REF_PORT_OF_SUPPLIER: ("suppliers", "supplier_id")}[reference_kind]
        return [r[0] for r in self._rows(f"SELECT {column} FROM {table} ORDER BY {column}")]

    def canonical_po(self, po_id: Any) -> str | None:
        """Stored spelling of a purchase-order id, or ``None`` if it does not exist."""
        try:
            return self._canonical_row_id(
                "purchase_orders", "po_id", po_id, UnknownOrderError, "purchase order id")
        except ScmError:
            return None

    def _canonical_id(self, entity_type: str, entity_id: str) -> str:
        """Canonical id of an existing entity (ids match case-insensitively)."""
        entity_type = self._check_type(entity_type)
        wanted = tokens(_require_text(entity_id, "entity_id", InvalidIdError))
        for entity in self._entities():
            if entity["entity_type"] == entity_type and tokens(entity["entity_id"]) == wanted:
                return entity["entity_id"]
        raise UnknownEntityError(
            f"no {entity_type} with id {entity_id!r}; use resolve_entity to map a name to an id")

    def _scope_suppliers(self, entity_type: str, canonical_id: str) -> list[str]:
        column = _SCOPE_COLUMN[entity_type]
        rows = self._rows(
            f"SELECT supplier_id FROM suppliers WHERE {column} = ? ORDER BY supplier_id",
            (canonical_id,))
        return [r[0] for r in rows]

    # ------------------------------------------------------------------
    # References: a notice may identify its entity by a table reference
    # instead of a name (data card section 5). Each lookup is one hop and
    # returns the entity the reference stands for; the event scope is then
    # that whole supplier or port, not just the order or SKU named.
    # ------------------------------------------------------------------

    def _supplier_entity(self, supplier_id: str) -> dict[str, Any]:
        rows = self._rows("SELECT supplier_id, name, primary_port FROM suppliers "
                          "WHERE supplier_id = ?", (supplier_id,))
        if not rows:
            raise UnknownEntityError(f"no supplier with id {supplier_id!r}")
        return {"entity_type": SUPPLIER, "entity_id": rows[0][0], "name": rows[0][1]}

    def lookup_order_supplier(self, po_id: str) -> dict[str, Any]:
        """The supplier of one purchase order (open or delivered).

        For notices that say "the supplier of purchase order PO-00431".
        Raises ``UnknownOrderError`` when the order does not exist.
        """
        po = self._canonical_row_id(
            "purchase_orders", "po_id", po_id, UnknownOrderError, "purchase order id")
        supplier_id, status = self._rows(
            "SELECT supplier_id, status FROM purchase_orders WHERE po_id = ?", (po,))[0]
        return {"reference_kind": REF_PO, "reference_value": po, "po_id": po,
                "order_status": status, **self._supplier_entity(supplier_id)}

    def lookup_shipment_supplier(self, shipment_id: str) -> dict[str, Any]:
        """The supplier that dispatched one shipment (shipment -> purchase
        order -> supplier). Raises ``UnknownShipmentError``."""
        shipment = self._canonical_row_id(
            "shipments", "shipment_id", shipment_id, UnknownShipmentError, "shipment id")
        rows = self._rows(
            "SELECT sh.po_id, po.supplier_id FROM shipments sh "
            "LEFT JOIN purchase_orders po ON po.po_id = sh.po_id WHERE sh.shipment_id = ?",
            (shipment,))
        po, supplier_id = rows[0]
        if supplier_id is None:
            raise UnknownOrderError(f"shipment {shipment} points at purchase order {po!r}, "
                                    "which does not exist")
        return {"reference_kind": REF_SHIPMENT, "reference_value": shipment,
                "shipment_id": shipment, "po_id": po, **self._supplier_entity(supplier_id)}

    def lookup_sku_primary_supplier(self, sku_id: str) -> dict[str, Any]:
        """The primary supplier of one SKU (``sku_suppliers.is_primary = 1``).

        Raises ``UnknownSkuError``; ``MissingSupplyLinkError`` when the SKU
        does not have exactly one primary link.
        """
        sku = self._canonical_row_id("skus", "sku_id", sku_id, UnknownSkuError, "SKU id")
        rows = self._rows("SELECT supplier_id FROM sku_suppliers WHERE sku_id = ? AND "
                          "is_primary = 1 ORDER BY supplier_id", (sku,))
        if len(rows) != 1:
            raise MissingSupplyLinkError(
                f"{sku} has {len(rows)} primary supplier links, expected exactly one")
        return {"reference_kind": REF_SKU, "reference_value": sku, "sku_id": sku,
                **self._supplier_entity(rows[0][0])}

    def lookup_supplier_port(self, supplier_id: str) -> dict[str, Any]:
        """The primary port of one supplier, as a port entity.

        For notices that say "the port used by <supplier>": resolve the
        supplier's name with ``resolve_entity`` first, then pass its id here.
        The affected entity is the returned port, not the supplier. Raises
        ``UnknownEntityError``.
        """
        canonical = self._canonical_id(SUPPLIER, supplier_id)
        name, port = self._rows("SELECT name, primary_port FROM suppliers WHERE supplier_id = ?",
                                (canonical,))[0]
        return {"reference_kind": REF_PORT_OF_SUPPLIER, "reference_value": canonical,
                "supplier_id": canonical, "supplier_name": name,
                "entity_type": PORT, "entity_id": port, "name": port}

    # ------------------------------------------------------------------
    # Orders and stock
    # ------------------------------------------------------------------

    def find_affected_orders(self, entity_type: str, entity_id: str) -> dict[str, Any]:
        """Open purchase orders exposed to a disruption on one entity.

        Rule: ``supplier`` = that supplier's open orders; ``port`` = open
        orders whose shipment ``origin_port`` is the port; ``region`` = open
        orders whose supplier's region is that region. ``suppliers_in_scope`` are
        the suppliers hit by the event (the supplier itself, or every
        supplier whose primary port / region is the entity); they are not
        offered as alternates.

        ``entity_id`` is a supplier id, a port name or a region name. An id
        that does not exist raises ``UnknownEntityError``; an entity that
        exists but has no open orders returns ``orders == []``.
        """
        entity_type = self._check_type(entity_type)
        canonical = self._canonical_id(entity_type, entity_id)
        where = {
            SUPPLIER: "po.supplier_id = ?",
            PORT: "sh.origin_port = ?",
            REGION: "su.region = ?",
        }[entity_type]
        rows = self._rows(
            "SELECT po.po_id, po.sku_id, po.supplier_id, po.quantity, sh.origin_port, "
            "       sh.current_eta "
            "FROM purchase_orders po "
            "JOIN suppliers su ON su.supplier_id = po.supplier_id "
            "LEFT JOIN shipments sh ON sh.po_id = po.po_id "
            f"WHERE po.status = ? AND {where} ORDER BY po.po_id",
            (OPEN_PO_STATUS, canonical))
        keys = ("po_id", "sku_id", "supplier_id", "quantity", "origin_port", "current_eta")
        return {
            "entity_type": entity_type,
            "entity_id": canonical,
            "suppliers_in_scope": self._scope_suppliers(entity_type, canonical),
            "orders": [dict(zip(keys, row)) for row in rows],
        }

    def get_stock_position(self, sku_id: str) -> dict[str, Any]:
        """On-hand stock, mean daily demand and the projected stock-out date.

        Rule: ``cover_days = floor(on_hand / daily_demand_mean)`` and
        ``stockout_date = as_of + cover_days``; safety stock is reported but
        not subtracted.
        """
        sku_id = self._canonical_row_id("skus", "sku_id", sku_id, UnknownSkuError, "SKU id")
        rows = self._rows(
            "SELECT i.on_hand, i.safety_stock, s.daily_demand_mean, s.criticality, "
            "       s.stockout_penalty_per_unit "
            "FROM skus s JOIN inventory i ON i.sku_id = s.sku_id WHERE s.sku_id = ?",
            (sku_id,))
        if not rows:
            raise UnknownSkuError(f"no SKU with id {sku_id!r}")
        on_hand, safety, demand, criticality, penalty = rows[0]
        return {
            "sku_id": sku_id,
            "as_of": self._as_of.isoformat(),
            "on_hand": on_hand,
            "safety_stock": safety,
            "daily_demand_mean": demand,
            "criticality": criticality,
            "stockout_penalty_per_unit": penalty,
            "cover_days": logic.cover_days(on_hand, demand),
            "stockout_date": logic.stockout_date(on_hand, demand, self._as_of).isoformat(),
        }

    # ------------------------------------------------------------------
    # Assessment
    # ------------------------------------------------------------------

    def assess_order(self, po_id: str, entity_type: str, entity_id: str,
                     delay_days: int) -> dict[str, Any]:
        """Stock-out risk and costed options for one open order hit by an event.

        The event (``entity_type``, ``entity_id``) is required because it
        decides which alternates are eligible: an alternate must be
        ``active`` and must not itself be hit by the same event. Rules:
        ``new_eta = shipments.current_eta + delay_days``; at risk iff
        ``new_eta`` is strictly after the stock-out date; options and their
        costs as in ``scm.logic.mitigation_options`` using the unit price on
        the order's own sku-supplier link; best option = lowest total cost
        (ties: earliest arrival, expedite < alternate_supplier < wait, lowest
        supplier id). ``delay_days`` must be a non-negative whole number
        (``7``, ``7.0`` and ``"7"`` are accepted).

        Raises ``UnknownOrderError``, ``OrderNotOpenError``,
        ``OrderNotInScopeError``, ``MissingShipmentError``,
        ``MissingSupplyLinkError``, ``UnknownEntityError`` or
        ``InvalidDelayError``.
        """
        entity_type = self._check_type(entity_type)
        canonical = self._canonical_id(entity_type, entity_id)
        delay = to_delay_days(delay_days)
        scope = self.find_affected_orders(entity_type, canonical)
        return self._assess(po_id, scope, delay)

    def _assess(self, po_id: str, scope: dict[str, Any], delay: int) -> dict[str, Any]:
        po_id = self._canonical_row_id(
            "purchase_orders", "po_id", po_id, UnknownOrderError, "purchase order id")
        rows = self._rows(
            "SELECT po.sku_id, po.supplier_id, po.quantity, po.status, sh.current_eta, "
            "       sh.shipment_id, s.daily_demand_mean, s.stockout_penalty_per_unit, "
            "       s.criticality, i.on_hand "
            "FROM purchase_orders po "
            "JOIN skus s ON s.sku_id = po.sku_id "
            "JOIN inventory i ON i.sku_id = po.sku_id "
            "LEFT JOIN shipments sh ON sh.po_id = po.po_id "
            "WHERE po.po_id = ?", (po_id,))
        if not rows:
            raise UnknownOrderError(f"no purchase order with id {po_id!r}")
        (sku_id, supplier_id, quantity, status, eta_text, shipment_id, demand, penalty,
         criticality, on_hand) = rows[0]
        if status != OPEN_PO_STATUS:
            raise OrderNotOpenError(f"purchase order {po_id} is {status!r}, not open")
        if shipment_id is None:
            raise MissingShipmentError(f"open purchase order {po_id} has no shipment / ETA")
        if po_id not in {o["po_id"] for o in scope["orders"]}:
            raise OrderNotInScopeError(
                f"purchase order {po_id} is not exposed to {scope['entity_type']} "
                f"{scope['entity_id']!r}")

        links = self._rows(
            "SELECT l.supplier_id, l.unit_price, l.standard_lead_time_days, "
            "       l.expedite_days_saved, l.expedite_premium_pct, su.status "
            "FROM sku_suppliers l JOIN suppliers su ON su.supplier_id = l.supplier_id "
            "WHERE l.sku_id = ? ORDER BY l.supplier_id", (sku_id,))
        current = None
        alternates: list[logic.SupplyTerms] = []
        excluded: list[dict[str, str]] = []
        hit = set(scope["suppliers_in_scope"])
        for link in links:
            terms = logic.SupplyTerms(link[0], float(link[1]), int(link[2]), int(link[3]),
                                      float(link[4]))
            if link[0] == supplier_id:
                current = terms
            elif link[0] in hit:
                excluded.append({"supplier_id": link[0], "reason": REASON_SAME_EVENT})
            elif link[5] != ACTIVE_SUPPLIER_STATUS:
                excluded.append({"supplier_id": link[0], "reason": REASON_ON_HOLD})
            else:
                alternates.append(terms)
        if current is None:
            raise MissingSupplyLinkError(
                f"supplier {supplier_id} has no sku_suppliers terms for {sku_id} ({po_id})")

        result = logic.assess(
            on_hand=on_hand, daily_demand=demand, stockout_penalty=penalty,
            quantity=int(quantity), current_eta=date.fromisoformat(eta_text),
            delay_days=delay, current=current, alternates=alternates, as_of=self._as_of,
        )
        return {
            "po_id": po_id,
            "sku_id": sku_id,
            "supplier_id": supplier_id,
            "criticality": criticality,
            "quantity": int(quantity),
            "on_hand": on_hand,
            "daily_demand_mean": demand,
            "delay_days": delay,
            **result.to_dict(),
            "excluded_alternates": excluded,
        }

    def assess_order_risk(self, po_id: str, entity_type: str, entity_id: str,
                          delay_days: int) -> dict[str, Any]:
        """Risk half of ``assess_order``: will the SKU run out before the
        delayed delivery? No options, no costs.

        Returns the order, its stock-out date, the delayed ETA, ``at_risk``,
        ``days_short`` / ``spare_days`` and ``severity`` (``severity_of``),
        plus the event scope it was computed for. Same errors as
        ``assess_order``.
        """
        entity_type = self._check_type(entity_type)
        canonical = self._canonical_id(entity_type, entity_id)
        full = self.assess_order(po_id, entity_type, canonical, delay_days)
        return {
            "entity_type": entity_type, "entity_id": canonical,
            **{k: full[k] for k in RISK_FIELDS},
            "severity": severity_of(full["at_risk"], full["criticality"]),
        }

    def get_mitigation_options(self, po_id: str, entity_type: str, entity_id: str,
                               delay_days: int) -> dict[str, Any]:
        """Option half of ``assess_order``: every costed response to one
        delayed order, in a fixed listing order that carries no preference:
        expedite, then each eligible alternate supplier, then wait.

        ``excluded_alternates`` lists suppliers that were not offered and why
        (hit by the same event, or on hold). Same errors as ``assess_order``.
        """
        entity_type = self._check_type(entity_type)
        canonical = self._canonical_id(entity_type, entity_id)
        full = self.assess_order(po_id, entity_type, canonical, delay_days)
        return {
            "entity_type": entity_type, "entity_id": canonical,
            "po_id": full["po_id"], "sku_id": full["sku_id"],
            "supplier_id": full["supplier_id"], "delay_days": full["delay_days"],
            "at_risk": full["at_risk"], "stockout_date": full["stockout_date"],
            "new_eta": full["new_eta"],
            "options": list(full["options"]),
            "excluded_alternates": full["excluded_alternates"],
        }

    def assess_event(self, entity_type: str, entity_id: str, delay_days: int) -> dict[str, Any]:
        """Assess every open order exposed to a disruption and give the outcome.

        Applies ``assess_order`` to each order from ``find_affected_orders``
        (in purchase-order id order) with the same delay. ``outcome`` is
        ``no_exposure`` when no open order is in scope, ``mitigate`` when at
        least one affected SKU is at risk, otherwise ``monitor``.
        """
        entity_type = self._check_type(entity_type)
        canonical = self._canonical_id(entity_type, entity_id)
        delay = to_delay_days(delay_days)
        scope = self.find_affected_orders(entity_type, canonical)
        orders = [self._assess(o["po_id"], scope, delay) for o in scope["orders"]]
        n_at_risk = sum(1 for o in orders if o["at_risk"])
        return {
            "entity_type": entity_type,
            "entity_id": canonical,
            "delay_days": delay,
            "as_of": self._as_of.isoformat(),
            "suppliers_in_scope": scope["suppliers_in_scope"],
            "affected_po_ids": [o["po_id"] for o in orders],
            "n_at_risk": n_at_risk,
            "outcome": logic.event_outcome(len(orders), n_at_risk),
            "orders": orders,
        }
