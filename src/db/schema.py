"""
Task 3: PostgreSQL schema for the Olist tables.

SQLAlchemy Core table definitions, not ORM models: every consumer of this data runs
analytical SQL (KPIs, feature extraction, the agent's read-only tools) rather than
loading individual row objects, and Core keeps the generated queries explicit.

Table names drop the `olist_` prefix and the `_dataset` suffix used in the CSV
filenames, because these names appear in every analytical query and in the SQL shown
as evidence alongside the agent's answers. SOURCE_FILES maps each CSV to its table so
the loader never has to guess.

Three constraint decisions come from measuring the real files rather than assuming,
and each is enforced here so a bad load fails at insert time instead of silently
corrupting a KPI:

1. reviews is keyed on (review_id, order_id), not review_id alone. 814 review_ids
   appear more than once across the 99,224 rows; the pair is unique.

2. products.product_category_name has no foreign key to product_category_translation.
   Two categories present in the product table, pc_gamer and
   portateis_cozinha_e_preparadores_de_alimentos, are absent from the translation
   file, so the constraint would reject those rows. Joins to the English name must be
   LEFT joins and must tolerate a null.

3. geolocation has a surrogate primary key. The table holds 1,000,163 crowd-sourced
   rows covering only 19,015 distinct postal prefixes, 261,831 of them exact duplicate
   rows, so no natural key exists.

Money is Numeric, not float: price and freight are summed into reported revenue and
freight figures, and binary floating point would make those totals depend on summation
order. Coordinates stay float because they feed distance arithmetic, never a reported
total.
"""

from __future__ import annotations

from sqlalchemy import (
    CheckConstraint,
    Column,
    Float,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    Numeric,
    SmallInteger,
    String,
    Table,
    Text,
    TIMESTAMP,
)

# Explicit naming convention so constraints and indexes have stable, readable names in
# migrations and in any error message Postgres raises, instead of generated ones.
NAMING_CONVENTION = {
    "ix": "ix_%(table_name)s_%(column_0_N_name)s",
    "uq": "uq_%(table_name)s_%(column_0_N_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s",
    "pk": "pk_%(table_name)s",
}

metadata = MetaData(naming_convention=NAMING_CONVENTION)

# Olist timestamps are naive local Brazilian time with no offset recorded, so they are
# stored without a time zone. Attaching UTC here would assert an offset the source data
# never provides; delivery-delay arithmetic is done between two columns of this same
# table, so it is unaffected.
Timestamp = TIMESTAMP(timezone=False)

# Money: 2 decimal places, max value in the source is 6,735.00 for price and 409.68 for
# freight, so 12 digits leaves ample room for summed aggregates.
Money = Numeric(12, 2)

# Brazilian state abbreviations are exactly 2 characters in all three tables carrying
# them. Postal prefixes are the first 5 digits of a CEP, stored as an integer because
# that is how the source encodes them and how the geolocation join key is expressed.
State = String(2)


customers = Table(
    "customers",
    metadata,
    Column("customer_id", String(32), primary_key=True),
    # Not unique: one person ordering twice gets two customer_id values but keeps one
    # customer_unique_id. Repeat-customer analysis must group on this column.
    Column("customer_unique_id", String(32), nullable=False),
    Column("customer_zip_code_prefix", Integer, nullable=False),
    Column("customer_city", String(64), nullable=False),
    Column("customer_state", State, nullable=False),
    Index("ix_customers_state_zip", "customer_state", "customer_zip_code_prefix"),
    comment="One row per order-time customer record, not per person.",
)

sellers = Table(
    "sellers",
    metadata,
    Column("seller_id", String(32), primary_key=True),
    Column("seller_zip_code_prefix", Integer, nullable=False),
    Column("seller_city", String(64), nullable=False),
    Column("seller_state", State, nullable=False),
    Index("ix_sellers_state_zip", "seller_state", "seller_zip_code_prefix"),
)

product_category_translation = Table(
    "product_category_translation",
    metadata,
    Column("product_category_name", String(64), primary_key=True),
    Column("product_category_name_english", String(64), nullable=False),
    comment="Covers 71 of the 73 categories present in products; join with LEFT JOIN.",
)

products = Table(
    "products",
    metadata,
    Column("product_id", String(32), primary_key=True),
    # Nullable, and deliberately not a foreign key: 610 products have no category and
    # 2 categories are missing from the translation table.
    Column("product_category_name", String(64), nullable=True),
    # Misspelled "lenght" in the source. Kept verbatim so the loaded table matches the
    # published dataset and anyone comparing against Kaggle sees the same columns;
    # renaming is a presentation concern for the query layer, not the raw load.
    Column("product_name_lenght", Integer, nullable=True),
    Column("product_description_lenght", Integer, nullable=True),
    Column("product_photos_qty", Integer, nullable=True),
    # 2 products are missing weight and dimensions; volumetric features must handle null.
    Column("product_weight_g", Integer, nullable=True),
    Column("product_length_cm", Integer, nullable=True),
    Column("product_height_cm", Integer, nullable=True),
    Column("product_width_cm", Integer, nullable=True),
    Index("ix_products_category", "product_category_name"),
)

orders = Table(
    "orders",
    metadata,
    Column("order_id", String(32), primary_key=True),
    Column(
        "customer_id",
        String(32),
        ForeignKey("customers.customer_id"),
        nullable=False,
    ),
    Column("order_status", String(16), nullable=False),
    Column("order_purchase_timestamp", Timestamp, nullable=False),
    # Every timestamp after purchase is nullable: an order that was never approved,
    # shipped or delivered legitimately has nulls here, and treating a null delivery
    # date as on-time is the single most likely way to corrupt the late-delivery label.
    Column("order_approved_at", Timestamp, nullable=True),
    Column("order_delivered_carrier_date", Timestamp, nullable=True),
    Column("order_delivered_customer_date", Timestamp, nullable=True),
    Column("order_estimated_delivery_date", Timestamp, nullable=False),
    # The label and eligibility filter read status and both delivery dates together;
    # the partial index keeps the delivered-order scan off the other 2,963 rows.
    Index("ix_orders_status", "order_status"),
    Index("ix_orders_purchase_timestamp", "order_purchase_timestamp"),
    Index(
        "ix_orders_delivered_dates",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
        postgresql_where=Column("order_status") == "delivered",
    ),
    CheckConstraint(
        "order_status IN ('created', 'approved', 'invoiced', 'processing', "
        "'shipped', 'delivered', 'unavailable', 'canceled')",
        name="order_status_known",
    ),
    comment="99,441 orders, 2016-2018. 775 of them have no row in order_items.",
)

order_items = Table(
    "order_items",
    metadata,
    # order_item_id is a per-order line number starting at 1, not a global identifier,
    # so the key is the pair.
    Column("order_id", String(32), ForeignKey("orders.order_id"), primary_key=True),
    Column("order_item_id", SmallInteger, primary_key=True),
    Column("product_id", String(32), ForeignKey("products.product_id"), nullable=False),
    Column("seller_id", String(32), ForeignKey("sellers.seller_id"), nullable=False),
    # The seller's contractual handling deadline. Comparing this against the carrier
    # handover date is how seller-side delay is separated from carrier-side delay.
    Column("shipping_limit_date", Timestamp, nullable=False),
    Column("price", Money, nullable=False),
    Column("freight_value", Money, nullable=False),
    Index("ix_order_items_seller_id", "seller_id"),
    Index("ix_order_items_product_id", "product_id"),
    CheckConstraint("price >= 0 AND freight_value >= 0", name="amounts_non_negative"),
)

order_payments = Table(
    "order_payments",
    metadata,
    Column("order_id", String(32), ForeignKey("orders.order_id"), primary_key=True),
    Column("payment_sequential", SmallInteger, primary_key=True),
    Column("payment_type", String(16), nullable=False),
    # Ranges 0-24 in the source; 0 appears alongside the not_defined payment type.
    Column("payment_installments", SmallInteger, nullable=False),
    Column("payment_value", Money, nullable=False),
    Index("ix_order_payments_type", "payment_type"),
    CheckConstraint(
        "payment_type IN ('credit_card', 'boleto', 'voucher', 'debit_card', "
        "'not_defined')",
        name="payment_type_known",
    ),
)

order_reviews = Table(
    "order_reviews",
    metadata,
    # Composite key: see note 1 in the module docstring. 814 review_ids repeat.
    Column("review_id", String(32), primary_key=True),
    Column("order_id", String(32), ForeignKey("orders.order_id"), primary_key=True),
    Column("review_score", SmallInteger, nullable=False),
    # 87,656 of 99,224 reviews have no title and 58,247 have no message. Text rather
    # than a bounded String: these are free-form customer comments.
    Column("review_comment_title", Text, nullable=True),
    Column("review_comment_message", Text, nullable=True),
    Column("review_creation_date", Timestamp, nullable=False),
    Column("review_answer_timestamp", Timestamp, nullable=False),
    Index("ix_order_reviews_order_id", "order_id"),
    Index("ix_order_reviews_score", "review_score"),
    CheckConstraint("review_score BETWEEN 1 AND 5", name="review_score_range"),
)

geolocation = Table(
    "geolocation",
    metadata,
    # Surrogate key: see note 3 in the module docstring. No natural key exists.
    Column("geolocation_sk", Integer, primary_key=True, autoincrement=True),
    Column("geolocation_zip_code_prefix", Integer, nullable=False),
    Column("geolocation_lat", Float, nullable=False),
    Column("geolocation_lng", Float, nullable=False),
    Column("geolocation_city", String(64), nullable=False),
    Column("geolocation_state", State, nullable=False),
    # The join key for every distance feature, and the only index that matters here.
    Index("ix_geolocation_zip_code_prefix", "geolocation_zip_code_prefix"),
    comment=(
        "Crowd-sourced coordinates at postal-prefix level, not exact addresses. "
        "Latitude spans 45.07 to -36.61 and longitude 121.11 to -101.47, well outside "
        "Brazil, so some rows are wrong; aggregate per prefix and filter outliers "
        "before deriving distances."
    ),
)


# Maps each source CSV to its table. The loader iterates this, and a test asserts it
# stays in step with the data contract in src.ingestion.validate_data, so adding a file
# in one place and forgetting the other fails pytest.
SOURCE_FILES: dict[str, Table] = {
    "olist_customers_dataset.csv": customers,
    "olist_sellers_dataset.csv": sellers,
    "product_category_name_translation.csv": product_category_translation,
    "olist_products_dataset.csv": products,
    "olist_orders_dataset.csv": orders,
    "olist_order_items_dataset.csv": order_items,
    "olist_order_payments_dataset.csv": order_payments,
    "olist_order_reviews_dataset.csv": order_reviews,
    "olist_geolocation_dataset.csv": geolocation,
}

# Insertion order that satisfies the foreign keys: parents before children. Postgres
# checks each constraint at statement time, so loading order_items before products
# fails. MetaData.sorted_tables derives this too, but naming it explicitly keeps the
# loader's behaviour obvious and lets a test assert the dependency order directly.
LOAD_ORDER: tuple[Table, ...] = (
    customers,
    sellers,
    product_category_translation,
    products,
    orders,
    order_items,
    order_payments,
    order_reviews,
    geolocation,
)
