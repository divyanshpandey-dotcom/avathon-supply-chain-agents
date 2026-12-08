"""SQLite schema of the agent-visible world and the code that writes it."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE suppliers (
    supplier_id TEXT PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    region TEXT NOT NULL,
    country TEXT NOT NULL,
    primary_port TEXT NOT NULL,
    lead_time_mean_days REAL NOT NULL,
    reliability_score REAL NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('active', 'on_hold'))
);
CREATE TABLE skus (
    sku_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    category TEXT NOT NULL,
    unit_cost REAL NOT NULL,
    daily_demand_mean REAL NOT NULL,
    daily_demand_std REAL NOT NULL,
    criticality TEXT NOT NULL CHECK (criticality IN ('low', 'medium', 'high')),
    stockout_penalty_per_unit REAL NOT NULL
);
CREATE TABLE sku_suppliers (
    sku_id TEXT NOT NULL REFERENCES skus(sku_id),
    supplier_id TEXT NOT NULL REFERENCES suppliers(supplier_id),
    unit_price REAL NOT NULL,
    standard_lead_time_days INTEGER NOT NULL,
    expedite_days_saved INTEGER NOT NULL,
    expedite_premium_pct REAL NOT NULL,
    is_primary INTEGER NOT NULL CHECK (is_primary IN (0, 1)),
    PRIMARY KEY (sku_id, supplier_id)
);
CREATE TABLE inventory (
    sku_id TEXT PRIMARY KEY REFERENCES skus(sku_id),
    on_hand INTEGER NOT NULL,
    safety_stock INTEGER NOT NULL
);
CREATE TABLE purchase_orders (
    po_id TEXT PRIMARY KEY,
    sku_id TEXT NOT NULL REFERENCES skus(sku_id),
    supplier_id TEXT NOT NULL REFERENCES suppliers(supplier_id),
    quantity INTEGER NOT NULL,
    order_date TEXT NOT NULL,
    promised_date TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('open', 'delivered'))
);
CREATE TABLE shipments (
    shipment_id TEXT PRIMARY KEY,
    po_id TEXT NOT NULL UNIQUE REFERENCES purchase_orders(po_id),
    status TEXT NOT NULL CHECK (status IN ('in_transit', 'delivered')),
    origin_port TEXT NOT NULL,
    original_eta TEXT NOT NULL,
    current_eta TEXT NOT NULL
);
CREATE TABLE disruption_events (
    event_id TEXT PRIMARY KEY,
    event_date TEXT NOT NULL,
    source TEXT NOT NULL,
    notice_text TEXT NOT NULL
);
"""
TABLE_COLUMNS = {
    "suppliers": ["supplier_id", "name", "region", "country", "primary_port",
                  "lead_time_mean_days", "reliability_score", "status"],
    "skus": ["sku_id", "name", "category", "unit_cost", "daily_demand_mean",
             "daily_demand_std", "criticality", "stockout_penalty_per_unit"],
    "sku_suppliers": ["sku_id", "supplier_id", "unit_price", "standard_lead_time_days",
                      "expedite_days_saved", "expedite_premium_pct", "is_primary"],
    "inventory": ["sku_id", "on_hand", "safety_stock"],
    "purchase_orders": ["po_id", "sku_id", "supplier_id", "quantity", "order_date",
                        "promised_date", "status"],
    "shipments": ["shipment_id", "po_id", "status", "origin_port", "original_eta",
                  "current_eta"],
    "disruption_events": ["event_id", "event_date", "source", "notice_text"],
}


def write_database(path: Path, tables: dict[str, list[dict[str, Any]]]) -> None:
    """Write the agent-visible tables to a fresh SQLite file.

    Only the columns in ``TABLE_COLUMNS`` are written; planning fields on the
    row dicts (keys starting with ``_``) never reach the database.
    """
    path.unlink(missing_ok=True)
    conn = sqlite3.connect(path)
    try:
        conn.executescript(SCHEMA)
        for table, columns in TABLE_COLUMNS.items():
            marks = ", ".join("?" for _ in columns)
            conn.executemany(
                f"INSERT INTO {table} ({', '.join(columns)}) VALUES ({marks})",
                [[row[c] for c in columns] for row in tables[table]],
            )
        conn.commit()
    finally:
        conn.close()
