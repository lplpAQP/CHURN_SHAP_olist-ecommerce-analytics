#!/usr/bin/env python3
"""
Standalone Lift & Gain Chart generator for a churn model pipeline.

What it does
------------
1. Loads customer-level modeling data from either:
   - a local CSV/parquet file, or
   - a PostgreSQL table/query
2. Loads a trained model from either:
   - a plain .joblib/.pkl model file, or
   - a saved bundle dict with keys like:
       {"model": ..., "feature_names": ..., "best_threshold": ...}
3. Recreates training-time missing flags used in the churn pipeline
4. Aligns feature columns to the exact training feature list if available
5. Splits the data into train/test using the chosen random state
6. Scores the test set with predicted churn probabilities
7. Builds a lift table by ranked bins
8. Saves:
   - lift_table.csv
   - gain_chart.png
   - lift_chart.png

Typical usage
-------------
CSV input + bundle model:
python Lift_Gain_Chart_standalone.py ^
  --input-csv "C:\\Users\\<your_path>\\customer_features_ml.csv" ^
  --model-path "C:\\Users\\<your_path>\\xgb_churn_model_bundle.joblib" ^
  --output-dir "C:\\Users\\<your_path>\\lift_gain_table"

Plain model file:
python Lift_Gain_Chart_standalone.py ^
  --input-csv customer_features_ml.csv ^
  --model-path xgb_churn_model.joblib ^
  --output-dir lift_gain_output

Notes
-----
- Default target column: churn_flag
- Default ID column dropped from features: customer_unique_id
- By default, the script drops common non-feature columns if present.
- The loaded model must support predict_proba().
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, Optional

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

try:
    from sqlalchemy import create_engine
except ImportError:
    create_engine = None


DEFAULT_DROP_COLUMNS = {
    "customer_unique_id",
    "churn_risk",
    "churn_risk_tier",
    "churn_risk_score",
    "first_order",
    "last_order",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate standalone lift and gain charts for a churn model."
    )

    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--input-csv", help="Path to input CSV file.")
    input_group.add_argument("--input-parquet", help="Path to input parquet file.")
    input_group.add_argument(
        "--db-url",
        help="SQLAlchemy PostgreSQL connection string, e.g. postgresql+psycopg2://user:pass@host:5432/db",
    )

    parser.add_argument(
        "--table",
        help="Table name to load when using --db-url. Example: customer_features_ml",
    )
    parser.add_argument(
        "--query",
        help="Custom SQL query to load when using --db-url. Overrides --table if both are provided.",
    )
    parser.add_argument(
        "--model-path",
        required=True,
        help="Path to trained model or bundle (.joblib or .pkl).",
    )
    parser.add_argument(
        "--target-col",
        default="churn_flag",
        help="Target column name. Default: churn_flag",
    )
    parser.add_argument(
        "--id-col",
        default="customer_unique_id",
        help="ID column to exclude from model features. Default: customer_unique_id",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.20,
        help="Test split size. Default: 0.20",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random state for train/test split. Default: 42",
    )
    parser.add_argument(
        "--n-bins",
        type=int,
        default=10,
        help="Number of ranked groups for lift table. Default: 10",
    )
    parser.add_argument(
        "--output-dir",
        default="lift_gain_output",
        help="Directory where outputs will be written. Default: lift_gain_output",
    )
    parser.add_argument(
        "--drop-cols",
        nargs="*",
        default=None,
        help="Optional extra columns to drop from features.",
    )
    parser.add_argument(
        "--no-stratify",
        action="store_true",
        help="Disable stratified train/test split.",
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
            raise ValueError("When using --db-url, you must provide either --table or --query.")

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
    extra_drop_cols: Optional[Iterable[str]] = None,
    required_feature_names: Optional[list[str]] = None,
) -> tuple[pd.DataFrame, pd.Series]:
    if target_col not in df.columns:
        raise KeyError(f"Target column '{target_col}' was not found in the input data.")

    working_df = df.copy()
    y = working_df[target_col]

    # Recreate missing-flag columns exactly like the training script
    if "avg_review_score" in working_df.columns and "avg_review_score_missing" not in working_df.columns:
        working_df["avg_review_score_missing"] = working_df["avg_review_score"].isnull().astype(int)

    if "avg_delivery_delay_days" in working_df.columns and "avg_delivery_delay_days_missing" not in working_df.columns:
        working_df["avg_delivery_delay_days_missing"] = working_df["avg_delivery_delay_days"].isnull().astype(int)

    drop_cols = set(DEFAULT_DROP_COLUMNS)
    drop_cols.add(target_col)

    if id_col:
        drop_cols.add(id_col)

    if extra_drop_cols:
        drop_cols.update(extra_drop_cols)

    existing_drop_cols = [col for col in drop_cols if col in working_df.columns]
    X = working_df.drop(columns=existing_drop_cols, errors="ignore")

    # Convert bools
    bool_cols = X.select_dtypes(include=["bool"]).columns.tolist()
    if bool_cols:
        X[bool_cols] = X[bool_cols].astype(int)

    # Convert datetimes to unix seconds
    datetime_cols = X.select_dtypes(include=["datetime64[ns]", "datetimetz"]).columns.tolist()
    for col in datetime_cols:
        X[col] = pd.to_datetime(X[col], errors="coerce").astype("int64") // 10**9

    # One-hot encode object/category columns if any
    object_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    if object_cols:
        print(f"Encoding categorical columns: {object_cols}")
        X = pd.get_dummies(X, columns=object_cols, dummy_na=True)

    # Numeric coercion + fill
    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.fillna(0)

    # Align to exact training feature list if bundle provides one
    if required_feature_names is not None:
        print("\nAligning features to saved training feature list...")

        missing_required = [col for col in required_feature_names if col not in X.columns]
        if missing_required:
            print("Missing required features not found in current input. They will be added with 0:")
            for col in missing_required:
                print(f" - {col}")
                X[col] = 0

        extra_cols = [col for col in X.columns if col not in required_feature_names]
        if extra_cols:
            print("Extra columns found in current input. They will be dropped:")
            for col in extra_cols:
                print(f" - {col}")
            X = X.drop(columns=extra_cols, errors="ignore")

        X = X[required_feature_names]

    if X.empty:
        raise ValueError("No usable feature columns remain after preprocessing.")

    print(f"Prepared features: {X.shape[1]:,} columns")
    print("Final feature order used for scoring:")
    for col in X.columns.tolist():
        print(f" - {col}")

    return X, y


def predict_probabilities(model, X_test: pd.DataFrame) -> np.ndarray:
    # Safety in case a bundle dict is accidentally passed here
    if isinstance(model, dict) and "model" in model:
        model = model["model"]

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_test)
        if probs.ndim == 2 and probs.shape[1] >= 2:
            return probs[:, 1]
        return probs.ravel()

    raise AttributeError(
        f"The loaded object is of type {type(model).__name__} and does not support "
        "predict_proba(). Lift/gain charts require probabilities."
    )


def build_lift_table(y_true: pd.Series, y_prob: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    df_eval = pd.DataFrame({
        "actual": pd.Series(y_true).reset_index(drop=True),
        "probability": pd.Series(y_prob).reset_index(drop=True),
    })

    df_eval = df_eval.sort_values("probability", ascending=False).reset_index(drop=True)

    # Rank-based bins for stability even with ties
    df_eval["rank"] = np.arange(1, len(df_eval) + 1)
    df_eval["bin"] = pd.qcut(df_eval["rank"], q=n_bins, labels=False, duplicates="drop") + 1

    lift_table = (
        df_eval.groupby("bin", as_index=False)
        .agg(customers=("actual", "count"), churners=("actual", "sum"))
        .sort_values("bin")
        .reset_index(drop=True)
    )

    lift_table["churn_rate"] = lift_table["churners"] / lift_table["customers"]
    lift_table["cum_customers"] = lift_table["customers"].cumsum()
    lift_table["cum_churners"] = lift_table["churners"].cumsum()

    total_customers = lift_table["customers"].sum()
    total_churners = lift_table["churners"].sum()

    if total_churners == 0:
        raise ValueError("No positive churn cases were found in the test set. Lift/gain charts cannot be computed.")

    lift_table["cum_customers_pct"] = lift_table["cum_customers"] / total_customers
    lift_table["cum_churners_pct"] = lift_table["cum_churners"] / total_churners
    lift_table["lift"] = lift_table["cum_churners_pct"] / lift_table["cum_customers_pct"]

    return lift_table


def save_gain_chart(lift_table: pd.DataFrame, output_path: Path) -> None:
    plt.figure(figsize=(8, 6))
    plt.plot(
        lift_table["cum_customers_pct"],
        lift_table["cum_churners_pct"],
        marker="o",
        label="Model",
    )
    plt.plot([0, 1], [0, 1], linestyle="--", label="Random")
    plt.title("Gain Chart")
    plt.xlabel("Percentage of Customers Targeted")
    plt.ylabel("Percentage of Churners Captured")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def save_lift_chart(lift_table: pd.DataFrame, output_path: Path) -> None:
    plt.figure(figsize=(8, 6))
    plt.plot(
        lift_table["cum_customers_pct"],
        lift_table["lift"],
        marker="o",
    )
    plt.axhline(1, linestyle="--")
    plt.title("Lift Chart")
    plt.xlabel("Percentage of Customers Targeted")
    plt.ylabel("Lift")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_data(args)
    model, required_feature_names, saved_threshold = load_model_artifact(args.model_path)

    X, y = prepare_features(
        df=df,
        target_col=args.target_col,
        id_col=args.id_col,
        extra_drop_cols=args.drop_cols,
        required_feature_names=required_feature_names,
    )

    stratify = None if args.no_stratify else y

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=stratify,
    )

    print(f"\nTrain shape: {X_train.shape}, Test shape: {X_test.shape}")
    print(f"Test churn rate: {float(pd.Series(y_test).mean()):.4f}")

    xgb_pred_prob = predict_probabilities(model, X_test)

    lift_table = build_lift_table(y_test, xgb_pred_prob, n_bins=args.n_bins)
    print("\nLift table preview:")
    print(lift_table.to_string(index=False))

    lift_csv = output_dir / "lift_table.csv"
    gain_png = output_dir / "gain_chart.png"
    lift_png = output_dir / "lift_chart.png"

    lift_table.to_csv(lift_csv, index=False)
    save_gain_chart(lift_table, gain_png)
    save_lift_chart(lift_table, lift_png)

    print("\nSaved outputs:")
    print(f"- {lift_csv}")
    print(f"- {gain_png}")
    print(f"- {lift_png}")

    if saved_threshold is not None:
        print(f"- Saved model threshold: {saved_threshold}")


if __name__ == "__main__":
    main()