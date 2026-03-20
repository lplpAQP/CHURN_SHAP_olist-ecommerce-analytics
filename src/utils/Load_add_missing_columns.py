"""
customer_features_ml_loader.py

Purpose
-------
Load `customer_features_ml` either from:
1) a local file (CSV / Parquet), or
2) a PostgreSQL table,

then verify the Recommended Final Feature Set and create any missing
derived columns in Python.

Recommended Final Feature Set
-----------------------------
customer_unique_id
churn_flag

# purchase volume
order_count
orders_per_month

# recency
recency_days

# monetary
total_spent
avg_order_value
spend_per_order
spend_per_day

# behavior
avg_installments
product_diversity

# satisfaction
avg_review_score
avg_delivery_delay_days

# purchase pattern
avg_days_between_orders
min_days_between_orders
max_days_between_orders
order_interval_variability

# churn signals
gap_acceleration
gap_ratio

# customer age
customer_lifetime_days

Notes
-----
- This script CREATES missing derived columns when possible:
    * orders_per_month
    * spend_per_order
    * spend_per_day
    * order_interval_variability
- It does NOT invent core columns if they do not exist in source data.
  Instead, it reports them as missing.
- If loading from PostgreSQL, you can optionally write the enriched data
  back to a new table.
"""

from __future__ import annotations

import os
from typing import Literal, Optional, Tuple, List

import numpy as np
import pandas as pd

# PostgreSQL imports
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine


# ---------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------

SOURCE_TYPE: Literal["file", "postgres"] = "file"

# --- Local file config ---
LOCAL_FILE_PATH = r"C:\User\<your_path>\customer_features_ml.csv"
# supported: .csv, .parquet

# --- PostgreSQL config ---
PG_HOST = ""
PG_PORT = ""
PG_DB = ""
PG_USER = ""
PG_PASSWORD = ""
PG_SCHEMA = ""
PG_TABLE = ""

# --- Output config ---
SAVE_TO_FILE = True
OUTPUT_FILE_PATH = r"C:\User\<your_path>\customer_features_ml_enriched.csv"

WRITE_BACK_TO_POSTGRES = False
OUTPUT_PG_TABLE = "customer_features_ml_enriched"


# ---------------------------------------------------------------------
# FEATURE DEFINITIONS
# ---------------------------------------------------------------------

FINAL_FEATURE_SET = [
    "customer_unique_id",
    "churn_flag",
    "order_count",
    "orders_per_month",
    "recency_days",
    "total_spent",
    "avg_order_value",
    "spend_per_order",
    "spend_per_day",
    "avg_installments",
    "product_diversity",
    "avg_review_score",
    "avg_delivery_delay_days",
    "avg_days_between_orders",
    "min_days_between_orders",
    "max_days_between_orders",
    "order_interval_variability",
    "gap_acceleration",
    "gap_ratio",
    "customer_lifetime_days",
]

# Core columns expected from your source table
BASE_REQUIRED_COLUMNS = [
    "customer_unique_id",
    "churn_flag",
    "order_count",
    "recency_days",
    "total_spent",
    "avg_order_value",
    "avg_installments",
    "product_diversity",
    "avg_review_score",
    "avg_delivery_delay_days",
    "avg_days_between_orders",
    "min_days_between_orders",
    "max_days_between_orders",
    "gap_acceleration",
    "gap_ratio",
    "customer_lifetime_days",
]

# Columns that can be created from existing columns
DERIVED_COLUMNS = [
    "orders_per_month",
    "spend_per_order",
    "spend_per_day",
    "order_interval_variability",
]


# ---------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------

def safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """
    Safe division that returns NaN where denominator is zero or null.
    """
    numerator = pd.to_numeric(numerator, errors="coerce")
    denominator = pd.to_numeric(denominator, errors="coerce")

    result = np.where(
        (denominator.notna()) & (denominator != 0),
        numerator / denominator,
        np.nan
    )
    return pd.Series(result, index=numerator.index)


def build_pg_engine() -> Engine:
    """
    Build a SQLAlchemy PostgreSQL engine.
    """
    conn_str = (
        f"postgresql+psycopg2://{PG_USER}:{PG_PASSWORD}"
        f"@{PG_HOST}:{PG_PORT}/{PG_DB}"
    )
    return create_engine(conn_str)


def load_from_file(file_path: str) -> pd.DataFrame:
    """
    Load data from CSV or Parquet.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".csv":
        df = pd.read_csv(file_path)
    elif ext == ".parquet":
        df = pd.read_parquet(file_path)
    else:
        raise ValueError("Unsupported file type. Use .csv or .parquet")

    return df


def load_from_postgres(engine: Engine, schema: str, table: str) -> pd.DataFrame:
    """
    Load a PostgreSQL table into pandas.
    """
    query = f'SELECT * FROM "{schema}"."{table}"'
    return pd.read_sql(query, engine)


def normalize_numeric_columns(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    """
    Convert listed columns to numeric if present.
    """
    for col in columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def create_missing_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create missing derived columns if source columns exist.
    """

    # 1) orders_per_month = order_count / (customer_lifetime_days / 30)
    if "orders_per_month" not in df.columns:
        if {"order_count", "customer_lifetime_days"}.issubset(df.columns):
            df["orders_per_month"] = safe_divide(
                df["order_count"],
                df["customer_lifetime_days"] / 30.0
            )

    # 2) spend_per_order = total_spent / order_count
    if "spend_per_order" not in df.columns:
        if {"total_spent", "order_count"}.issubset(df.columns):
            df["spend_per_order"] = safe_divide(
                df["total_spent"],
                df["order_count"]
            )

    # 3) spend_per_day = total_spent / customer_lifetime_days
    if "spend_per_day" not in df.columns:
        if {"total_spent", "customer_lifetime_days"}.issubset(df.columns):
            df["spend_per_day"] = safe_divide(
                df["total_spent"],
                df["customer_lifetime_days"]
            )

    # 4) order_interval_variability = max_days_between_orders - min_days_between_orders
    if "order_interval_variability" not in df.columns:
        if {"max_days_between_orders", "min_days_between_orders"}.issubset(df.columns):
            df["order_interval_variability"] = (
                pd.to_numeric(df["max_days_between_orders"], errors="coerce")
                - pd.to_numeric(df["min_days_between_orders"], errors="coerce")
            )

    return df


def check_feature_coverage(df: pd.DataFrame) -> Tuple[List[str], List[str], List[str]]:
    """
    Returns:
        present_final: final features currently present
        missing_final: final features still missing
        missing_base: base/core columns missing from source
    """
    present_final = [c for c in FINAL_FEATURE_SET if c in df.columns]
    missing_final = [c for c in FINAL_FEATURE_SET if c not in df.columns]
    missing_base = [c for c in BASE_REQUIRED_COLUMNS if c not in df.columns]
    return present_final, missing_final, missing_base


def print_summary(df: pd.DataFrame) -> None:
    """
    Print summary of feature coverage.
    """
    present_final, missing_final, missing_base = check_feature_coverage(df)

    print("\n" + "=" * 70)
    print("DATASET SUMMARY")
    print("=" * 70)
    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns):,}")

    print("\nPresent Final Features:")
    for c in present_final:
        print(f"  + {c}")

    print("\nMissing Final Features:")
    if missing_final:
        for c in missing_final:
            print(f"  - {c}")
    else:
        print("  None")

    print("\nMissing Base/Core Source Columns:")
    if missing_base:
        for c in missing_base:
            print(f"  - {c}")
    else:
        print("  None")

    print("\nColumn order preview:")
    ordered_cols = [c for c in FINAL_FEATURE_SET if c in df.columns]
    extra_cols = [c for c in df.columns if c not in FINAL_FEATURE_SET]
    print("  Final-set columns found:", ordered_cols)
    if extra_cols:
        print("  Extra columns kept:", extra_cols)


def reorder_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Reorder columns so final feature set appears first, then extras.
    """
    ordered = [c for c in FINAL_FEATURE_SET if c in df.columns]
    extras = [c for c in df.columns if c not in ordered]
    return df[ordered + extras]


def save_to_file(df: pd.DataFrame, output_path: str) -> None:
    """
    Save dataframe to CSV or Parquet based on file extension.
    """
    ext = os.path.splitext(output_path)[1].lower()

    if ext == ".csv":
        df.to_csv(output_path, index=False)
    elif ext == ".parquet":
        df.to_parquet(output_path, index=False)
    else:
        raise ValueError("Output file must be .csv or .parquet")

    print(f"\nSaved file to: {output_path}")


def write_to_postgres(
    df: pd.DataFrame,
    engine: Engine,
    schema: str,
    table: str,
    if_exists: Literal["fail", "replace", "append"] = "replace",
) -> None:
    """
    Write dataframe back to PostgreSQL.
    """
    df.to_sql(
        name=table,
        con=engine,
        schema=schema,
        if_exists=if_exists,
        index=False,
        method="multi",
        chunksize=10000,
    )
    print(f'\nWritten to PostgreSQL table: "{schema}"."{table}"')


# ---------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------

def main() -> None:
    # 1) Load data
    if SOURCE_TYPE == "file":
        print(f"Loading from local file: {LOCAL_FILE_PATH}")
        df = load_from_file(LOCAL_FILE_PATH)
        engine: Optional[Engine] = None

    elif SOURCE_TYPE == "postgres":
        print(f'Loading from PostgreSQL: "{PG_SCHEMA}"."{PG_TABLE}"')
        engine = build_pg_engine()
        df = load_from_postgres(engine, PG_SCHEMA, PG_TABLE)

    else:
        raise ValueError("SOURCE_TYPE must be 'file' or 'postgres'")

    # 2) Normalize numeric columns where relevant
    numeric_candidates = [
        "churn_flag",
        "order_count",
        "recency_days",
        "total_spent",
        "avg_order_value",
        "avg_installments",
        "product_diversity",
        "avg_review_score",
        "avg_delivery_delay_days",
        "avg_days_between_orders",
        "min_days_between_orders",
        "max_days_between_orders",
        "gap_acceleration",
        "gap_ratio",
        "customer_lifetime_days",
    ]
    df = normalize_numeric_columns(df, numeric_candidates)

    # 3) Create missing derived columns
    df = create_missing_derived_columns(df)

    # 4) Reorder columns
    df = reorder_columns(df)

    # 5) Print summary
    print_summary(df)

    # 6) Save results
    if SAVE_TO_FILE:
        save_to_file(df, OUTPUT_FILE_PATH)

    if WRITE_BACK_TO_POSTGRES:
        if SOURCE_TYPE != "postgres":
            engine = build_pg_engine()
        write_to_postgres(df, engine, PG_SCHEMA, OUTPUT_PG_TABLE, if_exists="replace")

    print("\nDone.")


if __name__ == "__main__":
    main()