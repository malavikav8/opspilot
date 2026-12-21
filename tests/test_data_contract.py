"""
Task 1 tests: the 9 Olist CSVs load and match the expected schema contract.

These require the real dataset at data/raw/ (see data/raw/README.md). They are
skipped, not failed, when the data hasn't been downloaded yet, so `pytest` stays
green on a fresh checkout and only turns red if the data is present but doesn't
match the contract.
"""

import pytest

from src.ingestion.validate_data import (
    EXPECTED_SCHEMA,
    RAW_DIR,
    DataContractError,
    build_quality_report,
    load_raw_tables,
    validate_schema,
)

DATA_AVAILABLE = all((RAW_DIR / fname).exists() for fname in EXPECTED_SCHEMA)

pytestmark = pytest.mark.skipif(
    not DATA_AVAILABLE,
    reason=f"Olist CSVs not found in {RAW_DIR}. See data/raw/README.md.",
)


@pytest.fixture(scope="module")
def tables():
    return load_raw_tables()


def test_all_expected_files_load(tables):
    assert set(tables.keys()) == set(EXPECTED_SCHEMA.keys())
    for name, df in tables.items():
        assert len(df) > 0, f"{name} loaded but is empty"


def test_schema_contract_passes_on_real_data(tables):
    validate_schema(tables)  # should not raise


def test_schema_contract_catches_missing_column(tables):
    broken = dict(tables)
    broken["olist_orders_dataset.csv"] = tables["olist_orders_dataset.csv"].drop(
        columns=["order_status"]
    )
    with pytest.raises(DataContractError):
        validate_schema(broken)


def test_quality_report_has_expected_keys(tables):
    validate_schema(tables)
    report = build_quality_report(tables)
    expected_keys = {
        "row_counts", "duplicate_order_ids", "order_status_breakdown",
        "delivered_orders_missing_delivered_date",
        "orders_missing_estimated_delivery_date",
        "customer_zip_geolocation_coverage", "seller_zip_geolocation_coverage",
    }
    assert expected_keys.issubset(report.keys())


def test_quality_report_counts_are_non_negative(tables):
    validate_schema(tables)
    report = build_quality_report(tables)
    assert report["duplicate_order_ids"] >= 0
    assert report["delivered_orders_missing_delivered_date"] >= 0
    assert 0.0 <= report["customer_zip_geolocation_coverage"] <= 1.0
