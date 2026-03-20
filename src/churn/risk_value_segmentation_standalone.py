#!/usr/bin/env python3
# ==========================================================
# RISK VALUE SEGMENTATION - STANDALONE
# ==========================================================
# What it does:
# 1. Loads customer_features_ml from CSV, parquet, or PostgreSQL
# 2. Loads a saved XGBoost model or model bundle (.joblib)
# 3. Rebuilds the feature set used during training
# 4. Scores all customers with churn probability
# 5. Creates a Risk-Value segmentation matrix
# 6. Saves outputs to:
#    C:\Users\<your_path>\risk_value_segmentation
#
# Outputs:
# - risk_value_segmentation_full.csv
# - risk_value_segment_counts.csv
# - risk_value_segmentation_matrix.png
#
# Example:
# python Risk_Value_Segmentation_standalone.py ^
#   --input-csv "C:\Users\<your_path>\customer_features_ml.csv" ^
#   --model-path "C:\Users\<your_path>\xgb_churn_model_bundle.joblib"
# ==========================================================

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

try:
    from sqlalchemy import create_engine
except ImportError:
    create_engine = None


OUTPUT_DIR = Path(
    r"C:\Users\<your_path>\risk_value_segmentation"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_TARGET_COL = "churn_flag"
DEFAULT_ID_COL = "customer_unique_id"
DEFAULT_VALUE_COL = "total_spent"

DEFAULT_DROP_COLUMNS = {
    "customer_unique_id",
    "churn_flag",
    "churn_risk",
    "churn_risk_tier",
    "churn_risk_score",
    "first_order",
    "last_order",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Standalone Risk-Value segmentation using a saved churn model."
    )

    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--input-csv", help="Path to input CSV file.")
    input_group.add_argument("--input-parquet", help="Path to input parquet file.")
    input_group.add_argument(
        "--db-url",
        help="SQLAlchemy PostgreSQL connection string."
    )

    parser.add_argument("--table", help="Table name when using --db-url.")
    parser.add_argument("--query", help="Custom SQL query when using --db-url.")
    parser.add_argument(
        "--model-path",
        required=True,
        help="Path to saved model or model bundle (.joblib/.pkl).",
    )
    parser.add_argument(
        "--target-col",
        default=DEFAULT_TARGET_COL,
        help=f"Target column name. Default: {DEFAULT_TARGET_COL}",
    )
    parser.add_argument(
        "--id-col",
        default=DEFAULT_ID_COL,
        help=f"ID column name. Default: {DEFAULT_ID_COL}",
    )
    parser.add_argument(
        "--value-col",
        default=DEFAULT_VALUE_COL,
        help=f"Customer value column. Default: {DEFAULT_VALUE_COL}",
    )

    return parser.parse_args()


def load_data(args: argparse.Namespace) -> pd.DataFrame:
    if args.input_csv:
        df = pd.read_csv(args.input_csv)
        print(f"Loaded CSV: {args.input_csv} -> {df.shape[0]:,} rows, {df.shape[1]:,} columns")
        return df

    if args.input_parquet:
        df = pd.read_parquet(args.input_parquet)
        print(f"Loaded parquet: {args.input_parquet} -> {df.shape[0]:,} rows, {df.shape[1]:,} columns")
        return df

    if args.db_url:
        if create_engine is None:
            raise ImportError(
                "sqlalchemy is not installed. Install it with: pip install sqlalchemy psycopg2-binary"
            )
        if not args.query and not args.table:
            raise ValueError("When using --db-url, provide either --table or --query.")

        engine = create_engine(args.db_url)
        sql = args.query if args.query else f"SELECT * FROM {args.table}"
        df = pd.read_sql(sql, engine)
        print(f"Loaded PostgreSQL data -> {df.shape[0]:,} rows, {df.shape[1]:,} columns")
        return df

    raise ValueError("No valid input source was provided.")


def load_model_artifact(model_path: str):
    artifact = joblib.load(model_path)

    if isinstance(artifact, dict) and "model" in artifact:
        model = artifact["model"]
        feature_names = artifact.get("feature_names")
        best_threshold = artifact.get("best_threshold")

        print("Loaded model bundle successfully.")
        print(f"Underlying model type: {type(model).__name__}")
        if feature_names is not None:
            print(f"Bundle feature count: {len(feature_names)}")
        if best_threshold is not None:
            print(f"Bundle best threshold: {best_threshold}")

        return model, feature_names, best_threshold

    print("Loaded plain model successfully.")
    print(f"Underlying model type: {type(artifact).__name__}")
    return artifact, None, None


def prepare_features(
    df: pd.DataFrame,
    target_col: str,
    id_col: Optional[str],
    required_feature_names: Optional[list[str]] = None,
) -> pd.DataFrame:
    working_df = df.copy()

    # Recreate missing-flag columns exactly like training
    if "avg_review_score" in working_df.columns and "avg_review_score_missing" not in working_df.columns:
        working_df["avg_review_score_missing"] = working_df["avg_review_score"].isnull().astype(int)

    if "avg_delivery_delay_days" in working_df.columns and "avg_delivery_delay_days_missing" not in working_df.columns:
        working_df["avg_delivery_delay_days_missing"] = working_df["avg_delivery_delay_days"].isnull().astype(int)

    drop_cols = set(DEFAULT_DROP_COLUMNS)

    # Keep target out of X if present
    if target_col in working_df.columns:
        drop_cols.add(target_col)

    if id_col:
        drop_cols.add(id_col)

    existing_drop_cols = [col for col in drop_cols if col in working_df.columns]
    X = working_df.drop(columns=existing_drop_cols, errors="ignore")

    bool_cols = X.select_dtypes(include=["bool"]).columns.tolist()
    if bool_cols:
        X[bool_cols] = X[bool_cols].astype(int)

    datetime_cols = X.select_dtypes(include=["datetime64[ns]", "datetimetz"]).columns.tolist()
    for col in datetime_cols:
        X[col] = pd.to_datetime(X[col], errors="coerce").astype("int64") // 10**9

    object_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    if object_cols:
        print(f"Encoding categorical columns: {object_cols}")
        X = pd.get_dummies(X, columns=object_cols, dummy_na=True)

    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.fillna(0)

    if required_feature_names is not None:
        print("\nAligning features to saved training feature list...")

        missing_required = [col for col in required_feature_names if col not in X.columns]
        if missing_required:
            print("Missing required features added as 0:")
            for col in missing_required:
                print(f" - {col}")
                X[col] = 0

        extra_cols = [col for col in X.columns if col not in required_feature_names]
        if extra_cols:
            print("Extra columns dropped:")
            for col in extra_cols:
                print(f" - {col}")
            X = X.drop(columns=extra_cols, errors="ignore")

        X = X[required_feature_names]

    if X.empty:
        raise ValueError("No usable feature columns remain after preprocessing.")

    print(f"Prepared features: {X.shape[1]:,} columns")
    return X


def predict_probabilities(model, X: pd.DataFrame):
    if isinstance(model, dict) and "model" in model:
        model = model["model"]

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)
        if getattr(probs, "ndim", 1) == 2 and probs.shape[1] >= 2:
            return probs[:, 1]
        return probs.ravel()

    raise AttributeError(
        f"The loaded object is of type {type(model).__name__} and does not support "
        "predict_proba()."
    )


def assign_segment(row, risk_threshold: float, value_threshold: float) -> str:
    if row["churn_probability"] >= risk_threshold and row["customer_value"] >= value_threshold:
        return "VIP At Risk"
    elif row["churn_probability"] >= risk_threshold and row["customer_value"] < value_threshold:
        return "Save Now"
    elif row["churn_probability"] < risk_threshold and row["customer_value"] >= value_threshold:
        return "Loyal Customers"
    else:
        return "Low Priority"


def main() -> None:
    args = parse_args()

    df = load_data(args)
    model, required_feature_names, saved_threshold = load_model_artifact(args.model_path)

    if args.value_col not in df.columns:
        raise KeyError(f"Value column '{args.value_col}' was not found in the input data.")

    X = prepare_features(
        df=df,
        target_col=args.target_col,
        id_col=args.id_col,
        required_feature_names=required_feature_names,
    )

    df_out = df.copy()
    df_out["churn_probability"] = predict_probabilities(model, X)
    df_out["customer_value"] = pd.to_numeric(df_out[args.value_col], errors="coerce").fillna(0)

    risk_threshold = float(df_out["churn_probability"].median())
    value_threshold = float(df_out["customer_value"].median())

    print(f"\nRisk threshold (median churn probability): {risk_threshold:.6f}")
    print(f"Value threshold (median customer value): {value_threshold:.2f}")

    df_out["segment"] = df_out.apply(
        assign_segment,
        axis=1,
        risk_threshold=risk_threshold,
        value_threshold=value_threshold,
    )

    segment_counts = (
        df_out["segment"]
        .value_counts(dropna=False)
        .rename_axis("segment")
        .reset_index(name="customer_count")
    )

    print("\nSegment counts:")
    print(segment_counts.to_string(index=False))

    # Plot
    plt.figure(figsize=(10, 7))
    sns.scatterplot(
        data=df_out,
        x="churn_probability",
        y="customer_value",
        hue="segment",
        alpha=0.6
    )
    plt.axvline(risk_threshold, linestyle="--")
    plt.axhline(value_threshold, linestyle="--")
    plt.title("Customer Risk–Value Segmentation Matrix")
    plt.xlabel("Churn Probability")
    plt.ylabel("Customer Value (Total Spend)")
    plt.tight_layout()

    plot_path = OUTPUT_DIR / "risk_value_segmentation_matrix.png"
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    plt.close()

    full_csv_path = OUTPUT_DIR / "risk_value_segmentation_full.csv"
    counts_csv_path = OUTPUT_DIR / "risk_value_segment_counts.csv"

    df_out.to_csv(full_csv_path, index=False)
    segment_counts.to_csv(counts_csv_path, index=False)

    print("\nSaved outputs:")
    print(f"- {full_csv_path}")
    print(f"- {counts_csv_path}")
    print(f"- {plot_path}")

    if saved_threshold is not None:
        print(f"- Saved churn classification threshold from model bundle: {saved_threshold}")


if __name__ == "__main__":
    main()