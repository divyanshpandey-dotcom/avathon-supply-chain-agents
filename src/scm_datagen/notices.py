"""Free-text disruption notices.

Each notice is assembled from an incident sentence, an impact sentence that
carries the delay, and optional harder material: an email / bulletin frame,
distractor numbers, dates and durations, a second entity that is explicitly
NOT affected, delays written as a date shift, in weeks, in words or as a
corrected figure, and entities named only by a reference that has to be
looked up in the tables. Every valid notice has exactly one defensible
reading; the features used are recorded for the answer key.

Wording comes in families (``config.NOTICE_FAMILIES``). Every table below has
a ``shared`` pool and may have a pool per family; a notice is written either
entirely from the shared pools or entirely from its dataset's own family
pools, so each split contains sentence patterns and layouts the other split
never shows. What differs between families is **phrasing and layout only**:
every delay notation (digits, words, weeks, hours, a sum of two durations, a
date shift written out or in ISO form, a corrected figure) and every kind of
reference is a shared capability that occurs in every split (validated).
"""

from __future__ import annotations

import re
from datetime import date, timedelta
from typing import Any

import numpy as np

from scm.logic import SIM_DATE
from scm_datagen import config as cfg
from scm_datagen.world import Row, pick, shuffled, uniform_int

SHARED = "shared"
NUMBER_WORDS = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen twenty twenty-one twenty-two twenty-three "
    "twenty-four twenty-five twenty-six twenty-seven twenty-eight twenty-nine thirty"
).split()
#: Features that make a notice "hard" for pattern matching (others are mild).
HARD_FEATURES = frozenset({"long_form", "unaffected_entity", "date_shift", "corrected_figure",
                           "weeks", "distractor_duration", "indirect_reference", "hours",
                           "sum_of_parts"})
DAYS_PER_WEEK, HOURS_PER_DAY = 7, 24
#: Delays up to this many days may be written in hours (one working week;
#: "240 hours" is not how anyone states a ten-day delay). Longer delays that
#: draw the hours notation fall back to digits.
MAX_DAYS_IN_HOURS = 7

INCIDENT: dict[str, dict[tuple[str, str], list[str]]] = {SHARED: {
    ("supplier", "strike"): [
        "Workers at {entity} walked out on {date}.",
        "{entity} has notified customers of a plant-wide strike.",
        "Union talks at {entity} broke down on {date} and production has stopped.",
    ],
    ("supplier", "quality_hold"): [
        "{entity} has placed outgoing lots on hold after a failed batch inspection.",
        "{entity} is re-inspecting finished goods following a customer complaint.",
    ],
    ("supplier", "customs"): [
        "Export documentation for {entity} is under customs audit and its consignments "
        "are being held.",
        "Shipments from {entity} have been selected for customs examination.",
    ],
    ("supplier", "factory_fire"): [
        "A fire broke out at the main production site of {entity} on {date}; no injuries "
        "were reported.",
        "{entity} reports fire damage to its finishing hall.",
    ],
    ("port", "port_congestion"): [
        "Severe vessel bunching is reported at {entity}.",
        "Yard utilisation at {entity} has reached critical levels.",
    ],
    ("port", "strike"): [
        "Dockworkers at {entity} began industrial action on {date}.",
        "Terminal operators at {entity} have stopped work.",
    ],
    ("port", "weather"): [
        "Severe weather has closed {entity} to vessel traffic.",
        "Storm damage has put several cranes at {entity} out of service.",
    ],
    ("port", "customs"): [
        "A customs systems outage at {entity} has created an export clearance backlog.",
        "A new inspection regime at {entity} means every export container is being scanned.",
    ],
    ("region", "strike"): [
        "A general transport strike across {entity} began on {date}.",
        "Trucking stoppages are spreading through {entity}.",
    ],
    ("region", "weather"): [
        "Widespread flooding across {entity} has disrupted inland transport.",
        "Road and rail closures are in force across {entity} after extreme weather.",
    ],
}, "dev": {
    ("supplier", "strike"): ["A labour dispute has halted the lines at {entity} since {date}."],
    ("supplier", "quality_hold"): [
        "{entity} has quarantined recent production pending a root-cause review."],
    ("supplier", "customs"): [
        "Customs has detained outbound freight from {entity} for a paperwork review."],
    ("supplier", "factory_fire"): [
        "Production at {entity} is suspended after a fire in its warehouse on {date}."],
    ("port", "port_congestion"): [
        "Berthing delays at {entity} have lengthened sharply this week."],
    ("port", "strike"): ["A walkout by crane operators has slowed {entity} since {date}."],
    ("port", "weather"): ["High winds have suspended crane operations at {entity}."],
    ("port", "customs"): [
        "Export clearance at {entity} is running well behind after a system migration."],
    ("region", "strike"): ["Hauliers across {entity} have been on strike since {date}."],
    ("region", "weather"): [
        "Heavy snowfall across {entity} has closed major freight corridors."],
}, "heldout": {
    ("supplier", "strike"): ["Staff at {entity} downed tools on {date} and the plant is idle."],
    ("supplier", "quality_hold"): [
        "A containment action is in force at {entity}: nothing leaves the dock until a "
        "sorting exercise is finished."],
    ("supplier", "customs"): [
        "The authorities have impounded export cargo belonging to {entity} while licences "
        "are checked."],
    ("supplier", "factory_fire"): [
        "A blaze on {date} put the press shop of {entity} out of action."],
    ("port", "port_congestion"): [
        "Ships are queuing at anchor outside {entity} and berth windows are being missed."],
    ("port", "strike"): [
        "Stevedores at {entity} have been refusing overtime and night shifts since {date}."],
    ("port", "weather"): ["A storm warning has halted all cargo handling at {entity}."],
    ("port", "customs"): [
        "Officers at {entity} are opening every outbound box for physical checks."],
    ("region", "strike"): [
        "A truckers' blockade has paralysed road freight throughout {entity} since {date}."],
    ("region", "weather"): [
        "Landslides and washed-out bridges have cut freight routes across {entity}."],
}}
AFFECTED = {SHARED: {
    "supplier": ["all open orders with {entity}", "every open order placed with {entity}"],
    "port": ["all shipments originating from {entity}", "every shipment loading at {entity}"],
    "region": ["all orders from suppliers in {entity}",
               "every shipment from suppliers located in {entity}"],
}, "dev": {
    "supplier": ["each purchase order currently open with {entity}"],
    "port": ["all cargo due to load at {entity}"],
    "region": ["open orders with any supplier based in {entity}"],
}, "heldout": {
    "supplier": ["whatever we still have on order from {entity}",
                 "every outstanding purchase order with {entity}"],
    "port": ["all consignments whose port of loading is {entity}",
             "any cargo of ours booked out of {entity}"],
    "region": ["the open orders of every vendor located in {entity}",
               "anything on order from suppliers within {entity}"],
}}
IMPACT = {SHARED: [
    "{Obj} will arrive {delay} later than currently scheduled.",
    "Expect {obj} to arrive {delay} later than currently scheduled.",
    "{Obj} will be delayed by {delay} against the current schedule.",
], "dev": [
    "The current ETA of {obj} moves out by {delay}.",
    "{Obj} will reach us {delay} after the currently scheduled date.",
], "heldout": [
    "Add {delay} to the current ETA of {obj}.",
    "Plan on {obj} landing {delay} behind the dates now in the system.",
    "We now expect a slip of {delay} on {obj}, counted from the present ETA.",
    "{Obj} will show up {delay} late relative to today's schedule.",
]}
#: A closure length alone would leave the total delay open, so say it is included.
CLOSURE_PREFIX = "Counting the closure itself and the backlog behind it, "
MILESTONE = {
    "supplier": "release of the finished goods",
    "port": "the next sailing for waiting cargo",
    "region": "resumption of line-haul departures",
}
DATE_SHIFT = {SHARED: [
    "{Milestone}, which was planned for {old}, is now set for {new}. {Obj} will arrive "
    "later by exactly the same number of days.",
], "dev": [
    "{Milestone} has slipped from {old} to {new}, and {obj} will slip by exactly the same "
    "number of days.",
], "heldout": [
    "{Milestone} moves from {old} to {new}; the arrival of {obj} moves one-for-one.",
]}
#: Date shifts alternate between written-out dates ("4 December") and ISO
#: dates ("2026-12-04") within every split, whatever the wording family.
ISO_DATE_FORMS = (False, True)
CORRECTED = {SHARED: [
    "An earlier advisory quoted a delay of {wrong}; that figure is withdrawn. The confirmed "
    "delay on {obj} is {delay}.",
    "Correction to our previous message, which said {wrong}: {obj} will arrive {delay} later "
    "than currently scheduled, and this figure is confirmed.",
], "dev": [
    "Please note the revised figure: {obj} will arrive {delay} later than currently "
    "scheduled, not {wrong} as first advised.",
], "heldout": [
    "Our first alert mentioned {wrong}. That is superseded: the hold-up on {obj} is now firm "
    "at {delay}.",
    "Update: add {delay} (previously communicated as {wrong}, now withdrawn) to the current "
    "ETA of {obj}.",
]}
#: Hours and sums: shared notations (the delay is still one whole number of
#: days), each with a shared pool and one pool per family.
HOURS = {SHARED: [
    "{Obj} will arrive {hours} hours later than currently scheduled.",
    "Expect {obj} to arrive {hours} hours later than currently scheduled.",
], "dev": [
    "The current ETA of {obj} moves out by {hours} hours.",
], "heldout": [
    "Add {hours} hours to the current ETA of {obj}.",
    "{Obj} will show up {hours} hours late relative to today's schedule.",
]}
SUM_OF_PARTS = {SHARED: [
    "{Obj} will be held up for {a} by the incident itself and for a further {b} while the "
    "backlog is cleared; both periods count towards the delay.",
], "dev": [
    "Two delays add up for {obj}: {a} of lost output and then {b} of catch-up, so the "
    "current ETA moves out by both together.",
], "heldout": [
    "Reckon on {a} before work restarts and {b} more to work through what has piled up; "
    "{obj} will be late by the sum of the two.",
    "Two things stack here: {a} of downtime, then {b} of queueing. {Obj} will run late by "
    "both added together.",
]}
MISSING = {SHARED: [
    "No estimate of the delay to {obj} is available yet; an update will follow.",
    "It is not yet known how long {obj} will be held up.",
], "dev": [
    "The length of the delay to {obj} has not been established.",
], "heldout": [
    "We cannot yet put a number on the hold-up for {obj}.",
    "How far {obj} will slip is still being worked out.",
]}
CONTRADICTION = {SHARED: [
    "One notice in this thread puts the delay on {obj} at {d1} days; a later message puts "
    "it at {d2} days. Neither figure has been confirmed.",
    "Sources disagree on the delay to {obj}: the broker states {d1} days, the supplier's own "
    "email states {d2} days, and neither has been confirmed.",
], "heldout": [
    "The carrier's portal shows a delay of {d1} days for {obj}, the forwarder's bulletin "
    "shows {d2} days, and we have not been able to verify either.",
]}
UNAFFECTED = {SHARED: {
    "supplier": "This does not concern {other}, which is operating normally.",
    "own_port": "{Other} itself is working normally; only this one supplier is affected.",
    "port": "{Other} is not affected and is working normally.",
    "region": "Suppliers in {other} are not affected.",
}, "heldout": {
    "supplier": "{Other} is a separate business and is not involved.",
    "own_port": "Operations at {other} are normal; the problem is confined to this one "
                "supplier.",
    "port": "Cargo moving through {other} is unaffected.",
    "region": "Vendors in {other} are outside the scope of this notice.",
}}
NUMBER_DISTRACTORS = {
    "supplier": ["About {n} staff work at the site.",
                 "Our records show {n} pallets left the site before the incident."],
    "port": ["Roughly {n} containers are waiting in the yard.",
             "Berth {small} remains closed to deep-sea vessels."],
    "region": ["Around {n} trucks are reported stranded.",
               "Local authorities have opened {small} relief corridors."],
}
DATE_DISTRACTORS = ["The next update will be issued on {later}.",
                    "This situation was first reported on {date}."]
DURATION_DISTRACTOR = {SHARED: [
    "The previous stoppage at this location, {n} days ago, was unrelated and caused no "
    "delays.",
], "heldout": [
    "A comparable incident last year took {n} days to clear, which is no guide to the "
    "present case.",
]}
EMAIL_SUBJECTS = ["Service update", "Operational advisory", "Customer notification"]
EMAIL_SENDERS = ["Customer Service Desk", "Logistics Control Tower", "Account Management"]
BULLETIN_TITLES = ["OPERATIONS BULLETIN", "DISRUPTION ADVISORY", "NETWORK ALERT"]
#: Long-form layouts every family uses, and the ones only one family uses.
FAMILY_LAYOUTS = {"dev": ["memo"], "heldout": ["newswire", "ticket"]}
#: How an entity is named when the notice gives only a reference. ``value``
#: is what the reader has to look up: a purchase order (its supplier), a
#: shipment (its order's supplier), a SKU (its ``is_primary`` supplier) or a
#: supplier (its ``primary_port``).
REFERENCE_MENTION = {
    "po_reference": {"dev": "the supplier of purchase order {value}",
                     "heldout": "the vendor fulfilling our order {value}"},
    "shipment_reference": {"dev": "the shipper of consignment {value}",
                           "heldout": "the firm behind delivery {value}"},
    "sku_primary_supplier": {"dev": "the primary supplier of {value} ({detail})",
                             "heldout": "the main vendor we buy {value} ({detail}) from"},
    "port_of_supplier": {"dev": "the port used by {value}",
                         "heldout": "the harbour {value} ships out of"},
}
SUPPLIER_REFERENCE_KINDS = ["po_reference", "shipment_reference", "sku_primary_supplier"]


def worded(table: dict[str, Any], wording: str) -> Any:
    """The pool of ``table`` for ``wording`` (shared if the family has none)."""
    return table.get(wording) or table[SHARED]


def cap(text: str) -> str:
    return text[0].upper() + text[1:]


def day_month(day: date, with_year: bool = False) -> str:
    text = f"{day.day} {day.strftime('%B')}"
    return f"{text} {day.year}" if with_year else text


def quota(rng: np.random.Generator, shares: dict[str, float], n: int) -> list[str]:
    """``n`` labels in shuffled order with counts proportional to ``shares``
    (largest remainder), so the mix does not depend on luck."""
    exact = {k: v * n / sum(shares.values()) for k, v in shares.items()}
    counts = {k: int(v) for k, v in exact.items()}
    by_remainder = sorted(shares, key=lambda k: (counts[k] - exact[k], k))
    for key in by_remainder[:n - sum(counts.values())]:
        counts[key] += 1
    return shuffled(rng, [k for k in shares for _ in range(counts[k])])


def delay_phrase(fmt: str, n_days: int) -> tuple[str, str]:
    """The delay as text, and the format actually used (weeks need >= 7 days)."""
    if fmt == "weeks" and n_days >= DAYS_PER_WEEK:
        weeks, rest = divmod(n_days, DAYS_PER_WEEK)
        text = f"{NUMBER_WORDS[weeks]} week{'s' if weeks > 1 else ''}"
        if rest:
            text += f" and {NUMBER_WORDS[rest]} day{'s' if rest > 1 else ''}"
        return text, "weeks"
    if fmt in ("words", "weeks"):
        return f"{NUMBER_WORDS[n_days]} days", "words"
    return f"{n_days} days", "digits"


def supplier_mention(rng: np.random.Generator, supplier: Row, varied: bool) -> str:
    """Full name, or a shortened / re-cased form that still names one supplier."""
    if not varied:
        return supplier["name"]
    root, descriptor = supplier["_root"], supplier["_descriptor"]
    forms = [f"{root} {descriptor}", f"{root} {descriptor.split()[0]}",
             f"{root.upper()} {descriptor}"]
    if not supplier["_has_sibling"]:
        forms.append(root)
    return pick(rng, forms)


def region_mention(name: str) -> str:
    return f"the {name}" if name == "Middle East" else name


def port_mention(name: str) -> str:
    return name if name.startswith("Port ") else f"the Port of {name}"


def place_mention(rng: np.random.Generator, scope: str, name: str) -> str:
    if scope == "region":
        return pick(rng, [region_mention(name), f"the {name} region"])
    if name.startswith("Port "):
        return name
    return pick(rng, [f"the Port of {name}", f"{name} port", f"the port of {name}"])


def choose_sources(rng: np.random.Generator, events: list[Row]) -> None:
    """Source channel by event type; no channel may be used by faults only."""
    def allowed(event: Row) -> list[str]:
        scope = event["scope_type"]
        options = [s for s in cfg.SOURCES[event["event_type"]]
                   if not (s == "supplier_email" and scope != "supplier")
                   and not (s == "port_authority_bulletin" and scope != "port")]
        return options or [cfg.FALLBACK_SOURCE]

    for event in events:
        event["source"] = pick(rng, allowed(event))
    clean = {e["source"] for e in events if e["category"] != "data_fault"}
    for event in events:
        if event["source"] not in clean:
            shared = [s for s in allowed(event) if s in clean]
            event["source"] = shared[0] if shared else cfg.FALLBACK_SOURCE


def _unaffected(rng: np.random.Generator, event: Row, suppliers: list[Row],
                by_id: dict[str, Row], wording: str) -> tuple[str, Row]:
    """A sentence naming a real entity that is explicitly not affected."""
    scope = event["scope_type"]
    texts = worded(UNAFFECTED, wording)
    main = by_id.get(event["entity_id"]) if scope == "supplier" else None
    if scope == "supplier":
        if main is not None and rng.random() < 0.5:
            port = main["primary_port"]
            mention = port_mention(port)
            return (cap(texts["own_port"].format(Other=cap(mention), other=mention)),
                    {"entity_type": "port", "entity_id": port, "name_as_written": port})
        siblings = [s for s in suppliers if main is not None and s is not main
                    and s["_root"] == main["_root"]]
        root = event["entity_name"].split()[0]
        others = siblings or [s for s in suppliers if s is not main and s["_root"] != root]
        other = pick(rng, others)
        return (texts["supplier"].format(other=other["name"], Other=other["name"]),
                {"entity_type": "supplier", "entity_id": other["supplier_id"],
                 "name_as_written": other["name"]})
    column = "primary_port" if scope == "port" else "region"
    names = sorted({s[column] for s in suppliers} - {event["entity_id"]})
    if scope == "port":
        region = next(s["region"] for s in suppliers if s["primary_port"] == event["entity_id"])
        near = sorted({s["primary_port"] for s in suppliers if s["region"] == region}
                      - {event["entity_id"]})
        names = near or names
    other = pick(rng, names)
    mention = region_mention(other) if scope == "region" else port_mention(other)
    text = texts[scope].format(other=mention, Other=cap(mention))
    return text, {"entity_type": scope, "entity_id": other, "name_as_written": other}


def _impact(rng: np.random.Generator, event: Row, obj: str, fmt: str | None,
            wording: str, iso: bool = False) -> tuple[str, list[str]]:
    """The sentence that carries (or fails to carry) the delay."""
    fault, n_days = event["fault"], event["delay_days"]
    event.update(delay_as_written=None, stated_delays=[], delay_format=None)
    event.setdefault("other_durations", [])
    if fault == "missing_delay":
        event["delay_days"] = None
        return cap(pick(rng, worded(MISSING, wording)).format(obj=obj)), []
    if fault == "contradictory_delay":
        pair = shuffled(rng, [n_days, n_days + uniform_int(rng, (4, 14))])
        event.update(stated_delays=pair, delay_days=None)
        text = pick(rng, worded(CONTRADICTION, wording))
        return text.format(obj=obj, d1=pair[0], d2=pair[1]), []
    if fmt == "date_shift":
        old = SIM_DATE + timedelta(days=uniform_int(rng, (1, 10)))
        new = old + timedelta(days=n_days)
        with_year = old.year != new.year
        old_text, new_text = day_month(old, with_year), day_month(new, with_year)
        if iso:
            old_text, new_text = old.isoformat(), new.isoformat()
        event.update(delay_as_written=f"{old_text} -> {new_text}", delay_format=fmt)
        text = pick(rng, worded(DATE_SHIFT, wording)).format(
            Milestone=cap(MILESTONE[event["scope_type"]]), old=old_text, new=new_text,
            Obj=cap(obj), obj=obj)
        return text, ["date_shift"] + (["iso_dates"] if iso else [])
    if fmt == "corrected":
        offsets = [d for d in (-6, -5, -4, -3, -2, 2, 3, 4, 5, 6) if n_days + d >= 2]
        wrong = n_days + pick(rng, offsets)
        phrase = f"{n_days} days"
        event.update(delay_as_written=phrase, delay_format=fmt)
        event["other_durations"].append({"text": f"{wrong} days", "role": "superseded"})
        text = pick(rng, worded(CORRECTED, wording)).format(
            wrong=f"{wrong} days", delay=phrase, obj=obj)
        return cap(text), ["corrected_figure"]
    if fmt == "hours":
        hours = n_days * HOURS_PER_DAY
        event.update(delay_as_written=f"{hours} hours", delay_format=fmt)
        text = pick(rng, worded(HOURS, wording)).format(hours=hours, obj=obj, Obj=cap(obj))
        return _closure(event, text), ["hours"]
    if fmt == "sum":
        first = uniform_int(rng, (1, n_days - 1))
        parts = [f"{n} day{'s' if n > 1 else ''}" for n in (first, n_days - first)]
        event.update(delay_as_written=" + ".join(parts), delay_format=fmt)
        text = pick(rng, worded(SUM_OF_PARTS, wording)).format(
            a=parts[0], b=parts[1], obj=obj, Obj=cap(obj))
        return text, ["sum_of_parts"]
    phrase, used = delay_phrase(fmt or "digits", n_days)
    event.update(delay_as_written=phrase, delay_format=used)
    text = pick(rng, worded(IMPACT, wording)).format(Obj=cap(obj), obj=obj, delay=phrase)
    return _closure(event, text), {"weeks": ["weeks"], "words": ["spelled_out"]}.get(used, [])


def _closure(event: Row, text: str) -> str:
    """Port-closure notices say that the closure is part of the stated delay."""
    if (event["scope_type"], event["event_type"]) == ("port", "weather"):
        return CLOSURE_PREFIX + text[0].lower() + text[1:]
    return text


def usable_format(fmt: str, n_days: int) -> str:
    """The notation a notice can actually use for ``n_days``: hours only up
    to ``MAX_DAYS_IN_HOURS`` days, a sum only when there are two days to split."""
    if fmt == "hours" and n_days > MAX_DAYS_IN_HOURS:
        return "digits"
    if fmt == "sum" and n_days < 2:
        return "digits"
    return fmt


def tidy(text: str) -> str:
    """Drop the doubled full stop after a name that ends in one ("Inc..")."""
    return re.sub(r"\.\.(?=\s|$)", ".", text)


def _distractors(rng: np.random.Generator, event: Row, fields: Row, with_duration: bool,
                 wording: str) -> tuple[list[str], list[str]]:
    numbers = pick(rng, NUMBER_DISTRACTORS[event["scope_type"]]).format(
        n=uniform_int(rng, (120, 900)), small=uniform_int(rng, (2, 9)))
    dates = pick(rng, DATE_DISTRACTORS).format(**fields)
    texts, features = [numbers, dates], ["distractor_numbers", "distractor_dates"]
    if with_duration:
        text = pick(rng, worded(DURATION_DISTRACTOR, wording))
        n = uniform_int(rng, (35, 90))
        texts.append(text.format(n=n))
        event["other_durations"].append({"text": f"{n} days", "role": "unrelated"})
        features.append("distractor_duration")
    return texts, features


def _frame(rng: np.random.Generator, style: str, incident: str, impact: str,
           unaffected: str | None, extras: list[str], fields: Row) -> str:
    """Lay the sentences out as a short note or in one of the long-form layouts."""
    if style == "plain":
        parts = [incident, impact] + ([unaffected] if unaffected else [])
        if unaffected and rng.random() < 0.5:
            parts = [incident, unaffected, impact]
        return " ".join(parts)
    notes = extras[1:] + ([unaffected] if unaffected else [])
    ref, issued = fields["ref"], fields["issued"]
    if style in ("email", "memo"):
        middle = [impact] + shuffled(rng, notes)
        if unaffected and rng.random() < 0.5:
            middle = [unaffected, impact] + [n for n in notes if n != unaffected]
        body = f"{incident} {extras[0]}\n\n{' '.join(middle)}"
        if style == "memo":
            return (f"MEMO {ref}\nTo: Supply planning\nFrom: {pick(rng, EMAIL_SENDERS)}\n"
                    f"Date: {issued}\n\n{body}")
        return (f"Subject: {pick(rng, EMAIL_SUBJECTS)} ({ref})\n\nDear customer,\n\n"
                f"{body}\n\nRegards,\n{pick(rng, EMAIL_SENDERS)}")
    notes = " ".join(shuffled(rng, notes))
    if style == "newswire":
        return (f"{issued} - TRADE WIRE {ref}\n\n{incident} {extras[0]} {notes}\n\n"
                f"Advice to shippers: {impact}")
    if style == "ticket":
        return (f"Ticket {ref} | Opened {issued} | Queue: inbound supply\n\n"
                f"Summary: {incident}\nDetails: {extras[0]} {notes}\n"
                f"Planner action: {impact}")
    return (f"{pick(rng, BULLETIN_TITLES)} {ref}\nIssued: {issued}\n\n"
            f"SITUATION: {incident} {extras[0]}\nIMPACT: {impact}\nNOTES: {notes}")


def choose_references(rng: np.random.Generator, events: list[Row], by_id: dict[str, Row],
                      lookups: Row, family: str) -> None:
    """Mark the notices that name their entity only by a database reference.

    ``event['reference']`` becomes ``{"kind", "value"}`` and
    ``event['_mention']`` the phrase used wherever the entity is named.
    Reference kinds are dealt from a shuffled deck so that each occurs.
    """
    for event in events:
        event["reference"] = None
    usable = [e for e in events if e["category"] != "data_fault" and e["entity_id"]]
    for scope, count in cfg.N_INDIRECT_REFERENCES.items():
        deck: list[str] = []
        for event in shuffled(rng, [e for e in usable if e["scope_type"] == scope])[:count]:
            detail = ""
            if scope == "port":
                kind = "port_of_supplier"
                value = by_id[pick(rng, event["suppliers"])]["name"]
            else:
                if not deck:
                    deck = shuffled(rng, SUPPLIER_REFERENCE_KINDS)
                kind = deck.pop()
                skus = lookups["primary_skus"].get(event["entity_id"], [])
                orders = lookups["orders"][event["entity_id"]]
                orders = [o for o in orders if o["status"] == "open"] or orders
                if kind == "sku_primary_supplier" and not skus:
                    kind = "po_reference"
                if kind == "sku_primary_supplier":
                    value, detail = pick(rng, skus)
                else:
                    order = pick(rng, orders)
                    value = order["po_id" if kind == "po_reference" else "shipment_id"]
            event["reference"] = {"kind": kind, "value": value}
            event["_mention"] = REFERENCE_MENTION[kind][family].format(value=value,
                                                                       detail=detail)


def write_notices(rng: np.random.Generator, events: list[Row], suppliers: list[Row],
                  family: str, lookups: Row) -> list[Row]:
    """Shuffle events, give them ids / dates / sources and render the notices.

    ``family`` is the dataset's wording family; ``lookups`` maps a supplier
    id to its orders and to the SKUs it is the primary source of (used for
    the notices that give only a reference).
    """
    by_id = {s["supplier_id"]: s for s in suppliers}
    events = shuffled(rng, events)
    choose_sources(rng, events)
    choose_references(rng, events, by_id, lookups, family)

    n_plain = round(cfg.PLAIN_NOTICE_SHARE * len(events))
    hard_flags = shuffled(rng, [False] * n_plain + [True] * (len(events) - n_plain))
    n_hard = len(events) - n_plain
    # Delay notations are dealt only to the notices that state a delay, so a
    # faulty notice never uses up a notation, and "hours" is moved to a short
    # delay when one exists (it falls back to digits otherwise).
    delay_faults = ("missing_delay", "contradictory_delay")
    formats: dict[int, str] = {}
    for is_hard, shares in ((False, cfg.PLAIN_DELAY_FORMATS), (True, cfg.HARD_DELAY_FORMATS)):
        slots = [i for i, (event, hard) in enumerate(zip(events, hard_flags))
                 if hard == is_hard and event["fault"] not in delay_faults]
        formats.update(zip(slots, quota(rng, shares, len(slots))))
        for i in slots:
            if formats[i] == "hours" and events[i]["delay_days"] > MAX_DAYS_IN_HOURS:
                j = next((j for j in slots if formats[j] != "hours"
                          and events[j]["delay_days"] <= MAX_DAYS_IN_HOURS), None)
                if j is not None:
                    formats[i], formats[j] = formats[j], formats[i]
    long_form = quota(rng, {"long": cfg.P_HARD_LONG_FORM, "short": 1 - cfg.P_HARD_LONG_FORM},
                      n_hard)
    with_other = quota(rng, {"yes": cfg.P_HARD_UNAFFECTED, "no": 1 - cfg.P_HARD_UNAFFECTED},
                       n_hard)
    with_duration = quota(rng, {"yes": cfg.P_LONG_DURATION_DISTRACTOR,
                                "no": 1 - cfg.P_LONG_DURATION_DISTRACTOR}, n_hard)
    wordings = quota(rng, {family: cfg.FAMILY_ONLY_SHARE, SHARED: 1 - cfg.FAMILY_ONLY_SHARE},
                     len(events))
    real = [e for e in events if e["scope_type"] == "supplier" and e["entity_id"]
            and not e["reference"]]
    varied = set(id(e) for e in shuffled(rng, real)[:round(cfg.VARIED_NAME_SHARE * len(real))])

    iso_deck: list[bool] = []
    for n, (event, hard) in enumerate(zip(events, hard_flags), start=1):
        event["event_id"], event["scenario_id"] = f"EVT-{n:03d}", f"SCN-{n:03d}"
        event_date = SIM_DATE - timedelta(days=uniform_int(rng, (0, cfg.MAX_EVENT_AGE_DAYS)))
        scope, features, wording = event["scope_type"], [], wordings.pop()
        if event["reference"]:
            written, mention = event["reference"]["value"], event.pop("_mention")
            features.append("indirect_reference")
        elif scope != "supplier":
            written = event["entity_name"]
            mention = place_mention(rng, scope, written)
        elif event["entity_id"]:
            written = mention = supplier_mention(rng, by_id[event["entity_id"]],
                                                 id(event) in varied)
            if written != event["entity_name"]:
                features.append("name_variant")
        else:
            written = mention = event["entity_name"]
        fields = {
            "entity": mention,
            "date": day_month(event_date - timedelta(days=1)),
            "later": day_month(event_date + timedelta(days=uniform_int(rng, (2, 5)))),
            "issued": day_month(event_date, with_year=True),
            "ref": (f"{chr(65 + int(rng.integers(26)))}{chr(65 + int(rng.integers(26)))}"
                    f"-{int(rng.integers(1000, 10000))}"),
        }
        fmt = formats.get(n - 1)
        if fmt is not None:
            fmt = usable_format(fmt, event["delay_days"])
        iso = False
        if fmt == "date_shift":
            if not iso_deck:
                iso_deck = shuffled(rng, list(ISO_DATE_FORMS))
            iso = iso_deck.pop()
        style, wants_other, wants_duration = "plain", False, False
        if hard:
            is_long = long_form.pop() == "long"
            wants_other = with_other.pop() == "yes"
            wants_duration = with_duration.pop() == "yes" and is_long
            if is_long:
                style = "email" if event["source"] in cfg.EMAIL_SOURCES else "bulletin"
                if wording != SHARED:
                    style = pick(rng, FAMILY_LAYOUTS[wording])
                features.append("long_form")
            elif fmt in ("digits", "words", None):
                wants_other = True   # a short hard notice needs one hard feature
        if event["fault"] == "missing_delay":
            wants_duration = False   # keep "no delay stated" free of any duration

        incidents = worded(INCIDENT, wording)[(scope, event["event_type"])]
        incident = cap(pick(rng, incidents).format(**fields))
        obj = pick(rng, worded(AFFECTED, wording)[scope]).format(**fields)
        event["other_durations"] = []
        impact, impact_features = _impact(rng, event, obj, fmt, wording, iso)
        features += impact_features
        unaffected, other = None, None
        if wants_other:
            unaffected, other = _unaffected(rng, event, suppliers, by_id, wording)
            features.append("unaffected_entity")
        extras: list[str] = []
        if style != "plain":
            extras, extra_features = _distractors(rng, event, fields, wants_duration, wording)
            features += extra_features
        if event["fault"] == "ambiguous_supplier":
            features.append("ambiguous_name")
        if event.get("near_miss_of"):
            features.append("near_miss_name")
        event.update(
            event_date=event_date.isoformat(),
            notice_text=tidy(_frame(rng, style, incident, impact, unaffected, extras,
                                    fields)),
            name_as_written=written, notice_style=style, notice_wording=wording,
            notice_features=sorted(features),
            notice_difficulty="hard" if HARD_FEATURES & set(features) else "plain",
            unaffected_entity=other,
        )
    return events
