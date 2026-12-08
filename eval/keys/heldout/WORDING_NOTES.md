# Held-out wording notes (scorer side; do not read while iterating)

This file lives next to the held-out answer key on purpose. It holds the
examples of held-out-only phrasing that used to be printed in
`data/DATA_CARD.md`. Nothing here may be copied into a prompt, a skill, a tool
description, a test or the data card; `tests/test_skills_hooks_memory.py`
fails if a four-word run that only held-out notices use appears in any of
those.

## Layouts only the held-out split uses

* trade-wire item (8 notices, generator style `newswire`)
* planner ticket (4 notices, generator style `ticket`)

## How the held-out split phrases the four kinds of reference

| Kind | Held-out wording |
|---|---|
| `po_reference` | "the vendor fulfilling our order PO-00431" |
| `shipment_reference` | "the company that dispatched shipment SHP-00431" |
| `sku_primary_supplier` | "our primary source for part SKU-0042 (...)" |
| `port_of_supplier` | "the port of loading for goods from X GmbH" |

The lookups are the same as in the dev split (data card, section 5).

## Source of truth

The sentence patterns themselves are in `src/scm_datagen/notices.py` (the
generator has to contain them). The counts are in
`eval/keys/heldout/answer_key.json` under `meta.report.notices`.
