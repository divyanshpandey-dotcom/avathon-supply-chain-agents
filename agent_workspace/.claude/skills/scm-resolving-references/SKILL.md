---
name: scm-resolving-references
description: How to establish the affected entity when the notice identifies it by reference (a purchase order, a shipment, a SKU, or the port a named supplier uses) instead of by name. Load before calling any lookup_* tool.
---

# Resolving an entity given by reference

A notice may identify the affected entity without naming it. This is a
normal, valid notice. Do not escalate it as an unknown entity and do not pass
the reference text to `resolve_entity`.

| The notice points at the entity through | Tool | `reference.kind` | `reference.value` |
| --- | --- | --- | --- |
| a purchase order id | `lookup_order_supplier` | `po_reference` | the PO id as written |
| a shipment / consignment id | `lookup_shipment_supplier` | `shipment_reference` | the shipment id as written |
| a SKU / part id (its primary supplier) | `lookup_sku_primary_supplier` | `sku_primary_supplier` | the SKU id as written |
| the port a named supplier ships through | `resolve_entity` on the supplier's name, then `lookup_supplier_port` with the supplier id it returned | `port_of_supplier` | the supplier's name as written |

Rules:

- Use the `entity_type` and `entity_id` the lookup returns, and cite the
  **lookup** result as the entity's `evidence_id`. `name_as_written` is the
  reference as the notice writes it.
- In the port case the affected entity is the **port**, not the supplier
  that was named to point at it. Every supplier that ships through that port
  is then in scope.
- The event covers the whole entity the reference leads to (all its open
  orders), not only the order, shipment or part that was mentioned.
- If the lookup fails because the record does not exist (`category`
  `not_found`), or the supplier name in a port reference is unknown, escalate
  with code `unknown_entity`; if that name is ambiguous, `ambiguous_entity`.
- A notice that names an entity **and** mentions a record id is usually
  naming the entity; the id is then detail, not a reference.
