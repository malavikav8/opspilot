"""
Task 1: Data validation and quality reporting for the Olist dataset.

Run as a script:
    python -m src.ingestion.validate_data

Produces a data quality report (printed and saved to data/processed/data_quality_report.json)
covering: presence/schema of all 9 source files, missing critical dates, duplicate order IDs,
order status breakdown (cancelled/unavailable orders are never silently treated as on-time
anywhere downstream), and geolocation coverage. Olist's geolocation is resolved at
postal-code-prefix level, not exact address - noted explicitly here because distance features
built later depend on it.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"
PROCESSED_DIR = Path(__file__).resolve().parents[2] / "data" / "processed"

# Expected source files and the columns each one must have.
# Column lists are not exhaustive, they are the columns later tasks (KPIs, features,
# eligibility) actually depend on, so a missing column fails loudly here instead of
# silently downstream.
EXPECTED_SCHEMA: dict[str, list[str]] = {
    "olist_orders_dataset.csv": [
        "order_id", "customer_id", "order_status",
        "order_purchase_timestamp", "order_approved_at",
        "order_delivered_carrier_date", "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ],
    "olist_order_items_dataset.csv": [
        "order_id", "order_item_id", "product_id", "seller_id",
        "shipping_limit_date", "price", "freight_value",
    ],
    "olist_order_payments_dataset.csv": [
        "order_id", "payment_sequential", "payment_type",
        "payment_installments", "payment_value",
    ],
    "olist_order_reviews_dataset.csv": [
        "review_id", "order_id", "review_score",
        "review_creation_date", "review_answer_timestamp",
    ],
    "olist_customers_dataset.csv": [
        "customer_id", "customer_unique_id",
        "customer_zip_code_prefix", "customer_city", "customer_state",
    ],
    "olist_sellers_dataset.csv": [
        "seller_id", "seller_zip_code_prefix", "seller_city", "seller_state",
    ],
    "olist_products_dataset.csv": [
        "product_id", "product_category_name",
    ],
    "product_category_name_translation.csv": [
        "product_category_name", "product_category_name_english",
    ],
    "olist_geolocation_dataset.csv": [
        "geolocation_zip_code_prefix", "geolocation_lat",
        "geolocation_lng", "geolocation_state",
    ],
}

DATE_COLUMNS = {
    "olist_orders_dataset.csv": [
        "order_purchase_timestamp", "order_approved_at",
        "order_delivered_carrier_date", "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ],
}


class DataContractError(Exception):
    """Raised when a raw file is missing or doesn't match the expected schema."""


def load_raw_tables(raw_dir: Path = RAW_DIR) -> dict[str, pd.DataFrame]:
    """Load all 9 expected CSVs, failing loudly and specifically if any are missing."""
    tables: dict[str, pd.DataFrame] = {}
    missing = []
    for filename in EXPECTED_SCHEMA:
        path = raw_dir / filename
        if not path.exists():
            missing.append(filename)
            continue
        tables[filename] = pd.read_csv(path)

    if missing:
        raise DataContractError(
            f"Missing {len(missing)} expected file(s) in {raw_dir}: {missing}. "
            f"See data/raw/README.md for how to download the Olist dataset."
        )
    return tables


def validate_schema(tables: dict[str, pd.DataFrame]) -> None:
    """Confirm every expected column is present in every table. Raises on any failure."""
    problems = []
    for filename, expected_cols in EXPECTED_SCHEMA.items():
        actual_cols = set(tables[filename].columns)
        missing_cols = [c for c in expected_cols if c not in actual_cols]
        if missing_cols:
            problems.append(f"{filename} is missing columns: {missing_cols}")

    if problems:
        raise DataContractError("Schema contract violated:\n" + "\n".join(problems))


def _parse_dates(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    df = df.copy()
    for col in columns:
        df[col] = pd.to_datetime(df[col], errors="coerce")
    return df


def build_quality_report(tables: dict[str, pd.DataFrame]) -> dict:
    """
    Produce the Task 1 data-quality report: row counts per table, duplicate order_id
    count, order_status breakdown (so cancelled/unavailable orders are visible, not
    hidden), missing critical delivery dates, and geolocation coverage at the
    zip-code-prefix level used for distance features later.
    """
    orders = _parse_dates(
        tables["olist_orders_dataset.csv"], DATE_COLUMNS["olist_orders_dataset.csv"]
    )
    customers = tables["olist_customers_dataset.csv"]
    sellers = tables["olist_sellers_dataset.csv"]
    geolocation = tables["olist_geolocation_dataset.csv"]

    row_counts = {name: len(df) for name, df in tables.items()}

    duplicate_order_ids = int(orders["order_id"].duplicated().sum())

    status_breakdown = {
        str(k): int(v)
        for k, v in orders["order_status"].value_counts(dropna=False).items()
    }

    delivered_mask = orders["order_status"] == "delivered"
    missing_delivered_date = int(
        (delivered_mask & orders["order_delivered_customer_date"].isna()).sum()
    )
    missing_estimated_date = int(orders["order_estimated_delivery_date"].isna().sum())

    # Geolocation coverage: what fraction of distinct customer / seller zip-code
    # prefixes (the join key) resolve to at least one coordinate in the geolocation
    # table. Olist's geolocation table has multiple crowd-sourced lat/lng rows per
    # prefix; coverage here just means "at least one match exists".
    geo_prefixes = set(geolocation["geolocation_zip_code_prefix"].unique())
    customer_prefixes = set(customers["customer_zip_code_prefix"].unique())
    seller_prefixes = set(sellers["seller_zip_code_prefix"].unique())

    customer_geo_coverage = len(customer_prefixes & geo_prefixes) / max(len(customer_prefixes), 1)
    seller_geo_coverage = len(seller_prefixes & geo_prefixes) / max(len(seller_prefixes), 1)

    return {
        "row_counts": row_counts,
        "duplicate_order_ids": duplicate_order_ids,
        "order_status_breakdown": status_breakdown,
        "delivered_orders_missing_delivered_date": missing_delivered_date,
        "orders_missing_estimated_delivery_date": missing_estimated_date,
        "customer_zip_geolocation_coverage": round(customer_geo_coverage, 4),
        "seller_zip_geolocation_coverage": round(seller_geo_coverage, 4),
        "note_on_geolocation": (
            "Geolocation is resolved at postal-code-prefix level, not exact address. "
            "Distance features derived from this later are an estimate, not a true "
            "shipping-route distance."
        ),
    }


def main() -> dict:
    tables = load_raw_tables()
    validate_schema(tables)
    report = build_quality_report(tables)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PROCESSED_DIR / "data_quality_report.json"
    out_path.write_text(json.dumps(report, indent=2, default=str))

    print(f"Loaded {len(tables)} tables from {RAW_DIR}")
    for name, count in report["row_counts"].items():
        print(f"  {name}: {count:,} rows")
    print(f"\nDuplicate order_ids: {report['duplicate_order_ids']}")
    print(f"Order status breakdown: {report['order_status_breakdown']}")
    print(f"Delivered orders missing delivered date: {report['delivered_orders_missing_delivered_date']}")
    print(f"Orders missing estimated delivery date: {report['orders_missing_estimated_delivery_date']}")
    print(f"Customer zip -> geolocation coverage: {report['customer_zip_geolocation_coverage']:.1%}")
    print(f"Seller zip -> geolocation coverage: {report['seller_zip_geolocation_coverage']:.1%}")
    print(f"\nFull report written to {out_path}")
    return report


if __name__ == "__main__":
    main()
