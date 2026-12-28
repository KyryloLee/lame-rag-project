"""Deterministic synthetic CSV generator for the fictional Northstar Robotics business.

The generated data deliberately carries codes that also appear in data/sample_docs/*.txt:
warranty_policy_code (WP-HOME-2025, WP-IND-2024), recall_bulletin_code (EB-07),
batch_code (B2025-14), and failure_code (OVERHEAT).
"""

from __future__ import annotations

import ast
import csv
import hashlib
import random
import re
from datetime import date, datetime, timedelta
from pathlib import Path

from rag.dwh.paths import SEED_DIR, sql_file

SEED = 42
START_DATE = datetime(2025, 7, 1, 9, 0, 0)
END_DATE = datetime(2026, 6, 30, 18, 0, 0)

PRODUCTS = [
    ("XR-4", "Northstar XR-4 Home Robot", "home_robot", 899.00, 520.00, "2025-01-15", "WP-HOME-2025", "EB-07"),
    ("XR-4-Pro", "Northstar XR-4 Pro Home Robot", "home_robot", 1199.00, 690.00, "2025-03-01", "WP-HOME-2025", ""),
    ("VB-2", "Northstar VB-2 Vacuum Bot", "home_robot", 449.00, 260.00, "2025-02-10", "WP-HOME-2025", ""),
    ("ARM-9", "Northstar ARM-9 Industrial Arm", "industrial_arm", 4200.00, 2550.00, "2024-06-01", "WP-IND-2024", ""),
    ("ARM-12", "Northstar ARM-12 Industrial Arm", "industrial_arm", 6800.00, 4100.00, "2024-09-15", "WP-IND-2024", ""),
    ("ARM-6", "Northstar ARM-6 Industrial Arm", "industrial_arm", 2900.00, 1800.00, "2024-03-10", "WP-IND-2024", ""),
    ("DX-100", "Northstar DX-100 Fast Charger", "charger", 129.00, 55.00, "2025-01-05", "WP-HOME-2025", ""),
    ("CH-30", "Northstar CH-30 Dock Charger", "charger", 179.00, 75.00, "2025-01-05", "WP-HOME-2025", ""),
    ("SENSOR-K2", "Northstar K2 Sensor Kit", "accessory", 89.00, 35.00, "2025-04-01", "WP-HOME-2025", ""),
    ("FILTER-F5", "Northstar F5 Filter Pack", "accessory", 59.00, 22.00, "2025-04-15", "WP-HOME-2025", ""),
    ("GRIP-G1", "Northstar G1 Robot Grip", "accessory", 39.00, 14.00, "2025-05-01", "WP-HOME-2025", ""),
    ("CAL-KIT", "Northstar Industrial Calibration Kit", "accessory", 210.00, 95.00, "2024-06-01", "WP-IND-2024", ""),
]

REGIONS = ["North America", "EMEA", "APAC", "LATAM"]
REGION_WEIGHTS = [0.42, 0.27, 0.21, 0.10]
SEGMENTS = ["consumer", "smb", "enterprise"]
SEGMENT_WEIGHTS = [0.62, 0.24, 0.14]
CHANNELS = ["online", "distributor", "direct"]
CHANNEL_WEIGHTS = [0.52, 0.30, 0.18]
PRODUCT_IDS = [p[0] for p in PRODUCTS]
PRODUCT_WEIGHTS = [0.18, 0.09, 0.10, 0.07, 0.05, 0.04, 0.13, 0.10, 0.08, 0.07, 0.05, 0.04]
FAILURE_COSTS = {
    "OVERHEAT": (140.0, 320.0),
    "BAT_DEGRADE": (70.0, 190.0),
    "SENSOR_CAL": (40.0, 120.0),
    "MOTOR_ERR": (90.0, 260.0),
    "CONNECTIVITY": (20.0, 80.0),
}
FAILURE_CODES = list(FAILURE_COSTS)
FAILURE_WEIGHTS = [0.16, 0.25, 0.21, 0.20, 0.18]

_COLUMN_BLOCK = re.compile(
    r"CREATE OR REPLACE TABLE (raw_\w+) AS\s*.*?columns\s*=\s*(\{[^}]+\})",
    re.S,
)


def raw_schemas() -> dict[str, dict[str, str]]:
    """Parse explicit CSV column types from dwh_sql/00_raw_load.sql (single source of truth)."""
    text = sql_file("00_raw_load.sql").read_text(encoding="utf-8")
    schemas = {m.group(1): ast.literal_eval(m.group(2)) for m in _COLUMN_BLOCK.finditer(text)}
    expected = {"raw_products", "raw_customers", "raw_orders", "raw_warranty_claims"}
    if set(schemas) != expected:
        raise ValueError(f"Unexpected raw tables in 00_raw_load.sql: {sorted(schemas)}")
    return schemas


def raw_load_sql(seed_dir: Path) -> str:
    return sql_file("00_raw_load.sql").read_text(encoding="utf-8").replace(
        "{{SEED_DIR}}", str(seed_dir.resolve()).replace("'", "''")
    )


def _write_csv(path: Path, columns: list[str], rows: list[tuple]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(columns)
        w.writerows(rows)


def _money(v: float) -> str:
    return f"{v:.2f}"


def _ts(dt: datetime | None) -> str:
    return dt.strftime("%Y-%m-%d %H:%M:%S") if dt else ""


def _random_date(rng: random.Random, start: date, end: date) -> date:
    return start + timedelta(days=rng.randrange((end - start).days + 1))


def generate_seed_csvs(seed_dir: Path = SEED_DIR, seed: int = SEED) -> dict[str, str]:
    """Write the four source CSVs; returns {filename: sha256}."""
    seed_dir = Path(seed_dir)
    seed_dir.mkdir(parents=True, exist_ok=True)
    schemas = raw_schemas()
    rng = random.Random(seed)

    # --- products ---
    products_rows = [
        (pid, name, cat, _money(price), _money(cost), launch, policy, bulletin)
        for pid, name, cat, price, cost, launch, policy, bulletin in PRODUCTS
    ]
    _write_csv(seed_dir / "products.csv", list(schemas["raw_products"]), products_rows)
    product_info = {p[0]: p for p in PRODUCTS}

    # --- customers ---
    customers = []
    for i in range(1, 801):
        cid = f"CUST-{i:04d}"
        name = f"Northstar Customer {i:04d}"
        region = rng.choices(REGIONS, weights=REGION_WEIGHTS, k=1)[0]
        segment = rng.choices(SEGMENTS, weights=SEGMENT_WEIGHTS, k=1)[0]
        signup = _random_date(rng, date(2024, 1, 1), date(2026, 6, 30))
        customers.append((cid, name, region, segment, signup.isoformat()))
    _write_csv(seed_dir / "customers.csv", list(schemas["raw_customers"]), customers)
    customer_info = {c[0]: c for c in customers}

    # --- orders ---
    span_seconds = int((END_DATE - START_DATE).total_seconds())
    orders = []
    order_num = 0

    def add_order(customer_row: tuple, product_id: str, order_dt: datetime, quantity: int,
                  batch_override: str | None = None, late_registration: bool = False) -> dict:
        nonlocal order_num
        order_num += 1
        oid = f"ORD-{order_num:06d}"
        cid, _, _, _, _ = customer_row
        price = product_info[product_id][3]
        cost = product_info[product_id][4]
        gross = quantity * price
        discount = round(gross * rng.uniform(0.0, 0.10), 2)
        net = round(gross - discount, 2)
        total_cost = round(quantity * cost, 2)
        status = rng.choices(["completed", "returned", "cancelled"], weights=[0.88, 0.07, 0.05], k=1)[0]
        channel = rng.choices(CHANNELS, weights=CHANNEL_WEIGHTS, k=1)[0]

        if batch_override is not None:
            batch_code = batch_override
        elif product_id == "XR-4" and date(2025, 9, 1) <= order_dt.date() <= date(2025, 11, 30):
            batch_code = "B2025-14" if rng.random() < 0.60 else "B2025-09"
        elif product_id == "XR-4":
            batch_code = rng.choice(["B2025-09", "B2025-21", "B2026-03"])
        else:
            batch_code = rng.choice(["", "", "", "B2025-02", "B2026-01"])

        registered = None
        if status == "completed":
            if product_id == "XR-4" and batch_code == "B2025-14":
                roll = rng.random()
                if roll < 0.65:
                    registered = order_dt + timedelta(days=rng.randint(45, 95))
                elif roll < 0.80:
                    registered = None
                else:
                    registered = order_dt + timedelta(days=rng.randint(3, 25))
            elif late_registration:
                registered = order_dt + timedelta(days=rng.randint(40, 90))
            elif rng.random() < 0.95:
                registered = order_dt + timedelta(days=rng.randint(2, 28))
            if registered and registered > END_DATE:
                registered = None

        rec = {
            "order_id": oid,
            "customer_id": cid,
            "product_id": product_id,
            "order_date": order_dt,
            "quantity": quantity,
            "unit_price": price,
            "discount_amount": discount,
            "net_revenue": net,
            "cost": total_cost,
            "status": status,
            "channel": channel,
            "batch_code": batch_code,
            "warranty_registered_at": registered,
        }
        orders.append(rec)
        return rec

    for _ in range(4000):
        cust = customer_info[f"CUST-{rng.randint(1, 800):04d}"]
        pid = rng.choices(PRODUCT_IDS, weights=PRODUCT_WEIGHTS, k=1)[0]
        dt = START_DATE + timedelta(seconds=rng.randrange(span_seconds))
        qty = rng.choices([1, 2, 3, 4], weights=[0.55, 0.26, 0.14, 0.05], k=1)[0]
        add_order(cust, pid, dt, qty)

    # Deliberate EMEA + enterprise seasonal spike in Nov-Dec 2025
    emea_ent = [c for c in customers if c[2] == "EMEA" and c[3] == "enterprise"]
    for _ in range(250):
        cust = rng.choice(emea_ent)
        pid = rng.choices(["ARM-9", "ARM-12", "ARM-6", "CAL-KIT"], weights=[0.35, 0.25, 0.25, 0.15], k=1)[0]
        dt = datetime(2025, rng.choice([11, 12]), rng.randint(1, 28),
                      rng.randint(8, 18), rng.randint(0, 59), 0)
        add_order(cust, pid, dt, rng.randint(4, 8))

    _write_csv(
        seed_dir / "orders.csv",
        list(schemas["raw_orders"]),
        [
            (
                o["order_id"], o["customer_id"], o["product_id"], _ts(o["order_date"]),
                o["quantity"], _money(o["unit_price"]), _money(o["discount_amount"]),
                _money(o["net_revenue"]), _money(o["cost"]), o["status"], o["channel"],
                o["batch_code"], _ts(o["warranty_registered_at"]),
            )
            for o in orders
        ],
    )

    # --- warranty claims ---
    claims = []
    claim_num = 0
    for o in orders:
        if o["status"] != "completed":
            continue
        if o["order_date"] > END_DATE - timedelta(days=10):
            continue
        is_recall_batch = o["product_id"] == "XR-4" and o["batch_code"] == "B2025-14"
        prob = 0.38 if is_recall_batch else 0.21
        if rng.random() >= prob:
            continue
        if is_recall_batch and rng.random() < 0.85:
            failure = "OVERHEAT"
        else:
            failure = rng.choices(FAILURE_CODES, weights=FAILURE_WEIGHTS, k=1)[0]
        claim_dt = o["order_date"] + timedelta(days=rng.randint(5, 180), hours=rng.randint(0, 12))
        if claim_dt > END_DATE:
            continue
        claim_num += 1
        lo, hi = FAILURE_COSTS[failure]
        repair_cost = round(rng.uniform(lo, hi), 2)
        claims.append((
            f"CLM-{claim_num:06d}", o["order_id"], o["customer_id"], o["product_id"],
            _ts(claim_dt), failure, o["batch_code"], _money(repair_cost),
            rng.randint(1, 21), "closed" if rng.random() < 0.76 else "open",
        ))
    _write_csv(seed_dir / "warranty_claims.csv", list(schemas["raw_warranty_claims"]), claims)

    return {
        name: hashlib.sha256((seed_dir / name).read_bytes()).hexdigest()
        for name in ("products.csv", "customers.csv", "orders.csv", "warranty_claims.csv")
    }
