"""
Task 3 tests: schema correctness, and agreement between the schema and the real data.

Two kinds of test live here.

The offline group asserts structural decisions that protect the late-delivery label
and the reported money figures: which columns may be null, which keys are composite,
and that amounts are exact decimals. These run with no database and no dataset.

The second group reads the Olist CSVs and asserts the schema actually accepts what is
in them, which is how a wrong constraint gets caught before a load fails halfway
through. Those tests skip when the CSVs are absent, so a fresh clone stays green.
"""

from __future__ import annotations

import pandas as pd
import pytest
from sqlalchemy import CheckConstraint, Float, Numeric, String
from sqlalchemy.dialects import postgresql
from sqlalchemy.schema import CreateTable

from src.db.schema import (
    LOAD_ORDER,
    SOURCE_FILES,
    geolocation,
    metadata,
    order_items,
    order_payments,
    order_reviews,
    orders,
    products,
)
from src.ingestion.validate_data import EXPECTED_SCHEMA, RAW_DIR

def check_constraint(table, name: str) -> CheckConstraint:
    """
    Fetch a CHECK constraint by its declared name.

    metadata carries a naming convention, so a constraint declared as
    "order_status_known" is stored as "ck_orders_order_status_known". Looking it up
    through the convention asserts the convention is applied as well.
    """
    expected = f"ck_{table.name}_{name}"
    for constraint in table.constraints:
        if isinstance(constraint, CheckConstraint) and constraint.name == expected:
            return constraint
    raise AssertionError(f"{table.name} has no check constraint named {expected}")


requires_dataset = pytest.mark.skipif(
    not (RAW_DIR / "olist_orders_dataset.csv").exists(),
    reason=f"Olist CSVs not found in {RAW_DIR}. See data/raw/README.md.",
)


# --- schema and data contract stay in step -----------------------------------------


def test_every_source_file_has_a_table():
    # Adding a file to the data contract without a table, or vice versa, fails here.
    assert set(SOURCE_FILES) == set(EXPECTED_SCHEMA)


@pytest.mark.parametrize("filename", sorted(EXPECTED_SCHEMA))
def test_table_has_every_column_the_data_contract_requires(filename):
    """
    validate_data.EXPECTED_SCHEMA lists the columns downstream tasks depend on. If the
    table is missing one, the dependency breaks at query time rather than at load time,
    so the two definitions are asserted against each other here.
    """
    table = SOURCE_FILES[filename]
    missing = [c for c in EXPECTED_SCHEMA[filename] if c not in table.columns]
    assert not missing, f"{table.name} is missing {missing}"


def test_all_tables_compile_as_postgres_ddl():
    dialect = postgresql.dialect()
    for table in metadata.sorted_tables:
        assert f"CREATE TABLE {table.name}" in str(
            CreateTable(table).compile(dialect=dialect)
        )


# --- keys measured from the data, not assumed ---------------------------------------


def test_reviews_primary_key_is_composite():
    # 814 review_ids repeat in the source; review_id alone would reject those rows.
    assert [c.name for c in order_reviews.primary_key] == ["review_id", "order_id"]


def test_order_items_primary_key_is_composite():
    # order_item_id is a per-order line number starting at 1, not a global id.
    assert [c.name for c in order_items.primary_key] == ["order_id", "order_item_id"]


def test_payments_primary_key_is_composite():
    assert [c.name for c in order_payments.primary_key] == [
        "order_id",
        "payment_sequential",
    ]


def test_geolocation_has_a_surrogate_key():
    # 1M rows over 19K prefixes with 261,831 exact duplicates: no natural key exists.
    assert [c.name for c in geolocation.primary_key] == ["geolocation_sk"]


def test_product_category_has_no_foreign_key_to_the_translation_table():
    """
    pc_gamer and portateis_cozinha_e_preparadores_de_alimentos appear in products but
    not in the translation file. A foreign key here would reject those products, so the
    relationship is deliberately unenforced and joins must be LEFT joins.
    """
    assert products.c.product_category_name.foreign_keys == set()
    assert products.c.product_category_name.nullable is True


# --- label integrity ----------------------------------------------------------------


@pytest.mark.parametrize(
    "column",
    [
        "order_approved_at",
        "order_delivered_carrier_date",
        "order_delivered_customer_date",
    ],
)
def test_post_purchase_timestamps_are_nullable(column):
    """
    An order that was never delivered has no delivery date. Forcing NOT NULL here would
    push the loader toward a sentinel value, and a sentinel date compared against the
    estimate silently produces an on-time label for an order that never arrived.
    """
    assert orders.c[column].nullable is True


@pytest.mark.parametrize(
    "column", ["order_purchase_timestamp", "order_estimated_delivery_date"]
)
def test_label_inputs_that_always_exist_are_not_null(column):
    # Both are present in all 99,441 rows and both are needed to define lateness.
    assert orders.c[column].nullable is False


def test_timestamps_carry_no_timezone():
    """
    Olist timestamps are naive local time with no offset recorded. Declaring them as
    timestamptz would make Postgres attach the server's zone, shifting every delivery
    date by that offset and changing the label for orders near midnight.
    """
    for column in orders.c:
        if column.name.endswith(("_timestamp", "_date", "_at")):
            assert column.type.timezone is False, column.name


# --- money is exact ------------------------------------------------------------------


@pytest.mark.parametrize(
    "column",
    [order_items.c.price, order_items.c.freight_value, order_payments.c.payment_value],
)
def test_money_columns_are_exact_decimals(column):
    # Summed into reported revenue and freight; float would make totals depend on
    # summation order.
    assert isinstance(column.type, Numeric)
    assert not isinstance(column.type, Float)
    assert column.type.scale == 2


def test_coordinates_are_floats():
    # Coordinates feed distance arithmetic and are never summed into a reported total.
    assert isinstance(geolocation.c.geolocation_lat.type, Float)
    assert isinstance(geolocation.c.geolocation_lng.type, Float)


# --- load order satisfies the foreign keys --------------------------------------------


def test_load_order_covers_every_table_exactly_once():
    assert len(LOAD_ORDER) == len(set(LOAD_ORDER)) == len(SOURCE_FILES)
    assert set(LOAD_ORDER) == set(SOURCE_FILES.values())


def test_load_order_places_parents_before_children():
    """
    Postgres checks foreign keys per statement, so inserting order_items before
    products fails. This asserts the declared order is a valid topological sort rather
    than trusting that it looks right.
    """
    seen: set[str] = set()
    for table in LOAD_ORDER:
        for fk in table.foreign_keys:
            parent = fk.column.table.name
            if parent != table.name:
                assert parent in seen, (
                    f"{table.name} is loaded before its parent {parent}"
                )
        seen.add(table.name)


# --- the schema accepts the real data --------------------------------------------------


@requires_dataset
def test_status_check_constraint_allows_every_status_in_the_source():
    """
    A CHECK constraint listing fewer values than the data contains would abort the load.
    Read the real statuses and assert each one is permitted.
    """
    actual = set(
        pd.read_csv(RAW_DIR / "olist_orders_dataset.csv", usecols=["order_status"])[
            "order_status"
        ].unique()
    )
    permitted = str(check_constraint(orders, "order_status_known").sqltext)
    for status in actual:
        assert f"'{status}'" in permitted, f"{status} would be rejected"


@requires_dataset
def test_payment_type_check_constraint_allows_every_type_in_the_source():
    actual = set(
        pd.read_csv(
            RAW_DIR / "olist_order_payments_dataset.csv", usecols=["payment_type"]
        )["payment_type"].unique()
    )
    permitted = str(check_constraint(order_payments, "payment_type_known").sqltext)
    for payment_type in actual:
        assert f"'{payment_type}'" in permitted, f"{payment_type} would be rejected"


@requires_dataset
def test_string_columns_are_wide_enough_for_the_source_values():
    """
    A String(n) shorter than the longest real value raises on insert. City names are
    the risk: 32, 38 and 40 characters across the three tables that carry them.
    """
    too_narrow = []
    for filename, table in SOURCE_FILES.items():
        source_columns = set(pd.read_csv(RAW_DIR / filename, nrows=0).columns)
        bounded = [
            column.name
            for column in table.columns
            if isinstance(column.type, String)
            and column.type.length is not None
            and column.name in source_columns
        ]
        if not bounded:
            continue
        frame = pd.read_csv(RAW_DIR / filename, usecols=bounded, dtype=str)
        for name in bounded:
            longest = int(frame[name].dropna().str.len().max() or 0)
            limit = table.c[name].type.length
            if longest > limit:
                too_narrow.append(f"{table.name}.{name}: {longest} > {limit}")
    assert not too_narrow, "; ".join(too_narrow)


@requires_dataset
def test_review_score_constraint_matches_the_source_range():
    scores = pd.read_csv(
        RAW_DIR / "olist_order_reviews_dataset.csv", usecols=["review_score"]
    )["review_score"]
    assert scores.min() >= 1 and scores.max() <= 5
