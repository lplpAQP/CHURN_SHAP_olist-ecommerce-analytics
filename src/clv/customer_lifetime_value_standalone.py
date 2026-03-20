#!/usr/bin/env python3
"""
Standalone Customer Lifetime Value (CLV) model script.

Purpose
-------
Train a simple CLV regression model from a local customer_features_ml dataset,
score all customers, and save evaluation artifacts to an output folder.

Expected usage (PowerShell)
---------------------------
python "D:/LPLP/PROJECTS/Customer_Segmentation/Face_2_Python/customer_lifetime_value_standalone.py" --input-path "<your_path>/customer_features_ml" --output-dir "<your_path>/customer_live_value"

The script accepts a bare input path without extension and will try common file
extensions automatically.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import List, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


DEFAULT_FEATURES = [
    "order_count",
    "orders_per_month",
    "recency_days",
    "avg_order_value",
    "spend_per_order",
    "spend_per_day",
    "avg_installments",
    "product_diversity",
    "avg_review_score",
    "avg_delivery_delay_days",
    "avg_days_between_orders",
    "order_interval_variability",
    "gap_ratio",
    "customer_lifetime_days",
]

ID_COLUMN_CANDIDATES = ["customer_unique_id", "customer_id"]
OPTIONAL_HELPFUL_COLUMNS = ["total_spent", "churn_flag", "churn_risk", "churn_risk_tier"]
COMMON_EXTENSIONS = [".csv", ".parquet", ".xlsx", ".xls", ".pkl", ".joblib"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Standalone Customer Lifetime Value model")
    parser.add_argument(
        "--input-path",
        default=r"C:\<your_path>\customer_features_ml",
        help="Path to the customer_features_ml file. Extension is optional.",
    )
    parser.add_argument(
        "--output-dir",
        default=r"C:\<your_path>\customer_live_value",
        help="Folder where outputs will be saved.",
    )
    parser.add_argument(
        "--prediction-horizon-days",
        type=int,
        default=180,
        help="Forecast horizon in days for the CLV target approximation.",
    )
    parser.add_argument(
        "--outlier-quantile",
        type=float,
        default=0.99,
        help="Upper quantile cutoff for clv_target outlier filtering.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.25,
        help="Holdout share for evaluation.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=25,
        help="How many highest-CLV customers to save in the top customer file.",
    )
    return parser.parse_args()


def ensure_output_dir(path: str | Path) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def resolve_input_path(input_path: str | Path) -> Path:
    p = Path(input_path)

    if p.exists() and p.is_file():
        return p

    if p.suffix:
        raise FileNotFoundError(f"Input file not found: {p}")

    for ext in COMMON_EXTENSIONS:
        candidate = Path(f"{p}{ext}")
        if candidate.exists() and candidate.is_file():
            return candidate

    if p.exists() and p.is_dir():
        matches = []
        for ext in COMMON_EXTENSIONS:
            matches.extend(list(p.glob(f"*{ext}")))
        if len(matches) == 1:
            return matches[0]

    tried = ", ".join(str(Path(f"{p}{ext}")) for ext in COMMON_EXTENSIONS)
    raise FileNotFoundError(
        "Could not find input dataset. Tried: "
        f"{tried}. Pass the full file path with extension if needed."
    )


def load_dataset(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()

    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    if suffix in {".pkl", ".joblib"}:
        obj = joblib.load(path)
        if isinstance(obj, pd.DataFrame):
            return obj
        raise ValueError(f"Loaded object from {path.name} is not a pandas DataFrame.")

    raise ValueError(f"Unsupported file type: {suffix}")


def choose_id_column(df: pd.DataFrame) -> str | None:
    for col in ID_COLUMN_CANDIDATES:
        if col in df.columns:
            return col
    return None


def validate_and_prepare(df: pd.DataFrame, horizon_days: int, outlier_quantile: float) -> Tuple[pd.DataFrame, List[str], str | None]:
    missing_required_sources = []

    if "spend_per_day" not in df.columns:
        missing_required_sources.append("spend_per_day")

    if missing_required_sources:
        raise ValueError(
            "Missing required column(s) to build the CLV target: "
            + ", ".join(missing_required_sources)
        )

    available_features = [c for c in DEFAULT_FEATURES if c in df.columns]
    missing_features = [c for c in DEFAULT_FEATURES if c not in df.columns]

    if len(available_features) < 6:
        raise ValueError(
            "Too few model features found. Available features: "
            f"{available_features}. Missing: {missing_features}"
        )

    work = df.copy()
    work["clv_target"] = pd.to_numeric(work["spend_per_day"], errors="coerce") * horizon_days
    work = work.replace([np.inf, -np.inf], np.nan)
    work = work.dropna(subset=["clv_target"])

    if work.empty:
        raise ValueError("No valid rows remain after creating clv_target.")

    cutoff = work["clv_target"].quantile(outlier_quantile)
    work = work[work["clv_target"] <= cutoff].copy()

    if work.empty:
        raise ValueError("No valid rows remain after outlier filtering.")

    for col in available_features:
        work[col] = pd.to_numeric(work[col], errors="coerce")

    work[available_features] = work[available_features].fillna(0)

    id_col = choose_id_column(work)
    return work, available_features, id_col


def make_regressor(random_state: int) -> xgb.XGBRegressor:
    return xgb.XGBRegressor(
        n_estimators=400,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        random_state=random_state,
        n_jobs=4,
    )


def rmse(y_true: pd.Series, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def save_feature_importance(importance_df: pd.DataFrame, output_dir: Path) -> None:
    importance_df.to_csv(output_dir / "clv_feature_importance.csv", index=False)

    plt.figure(figsize=(10, 6))
    ranked = importance_df.sort_values("importance", ascending=True)
    plt.barh(ranked["feature"], ranked["importance"])
    plt.title("CLV Model Feature Importance")
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(output_dir / "clv_feature_importance.png", dpi=160)
    plt.close()


def save_distribution(df: pd.DataFrame, output_dir: Path) -> None:
    plt.figure(figsize=(9, 6))
    plt.hist(df["predicted_clv_180d"], bins=30)
    plt.title("Predicted Customer Lifetime Value Distribution")
    plt.xlabel("Predicted CLV (next 180 days)")
    plt.ylabel("Customers")
    plt.tight_layout()
    plt.savefig(output_dir / "predicted_clv_distribution.png", dpi=160)
    plt.close()


def save_actual_vs_pred(y_test: pd.Series, pred: np.ndarray, output_dir: Path) -> None:
    plt.figure(figsize=(7, 7))
    plt.scatter(y_test, pred, alpha=0.5)
    low = min(float(y_test.min()), float(np.min(pred)))
    high = max(float(y_test.max()), float(np.max(pred)))
    plt.plot([low, high], [low, high])
    plt.title("Actual vs Predicted CLV")
    plt.xlabel("Actual CLV Target")
    plt.ylabel("Predicted CLV")
    plt.tight_layout()
    plt.savefig(output_dir / "actual_vs_predicted_clv.png", dpi=160)
    plt.close()


def add_clv_tiers(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    try:
        work["predicted_clv_tier"] = pd.qcut(
            work["predicted_clv_180d"],
            q=4,
            labels=["Low", "Medium", "High", "Very High"],
            duplicates="drop",
        )
    except ValueError:
        work["predicted_clv_tier"] = "Unassigned"
    return work


def main() -> None:
    args = parse_args()
    output_dir = ensure_output_dir(args.output_dir)

    print("=" * 70)
    print("CUSTOMER LIFETIME VALUE (CLV) MODEL - STANDALONE")
    print("=" * 70)
    print(f"Input path argument : {args.input_path}")
    print(f"Output directory    : {output_dir}")

    dataset_path = resolve_input_path(args.input_path)
    print(f"Resolved dataset    : {dataset_path}")

    df = load_dataset(dataset_path)
    print(f"Rows loaded         : {len(df):,}")
    print(f"Columns loaded      : {len(df.columns):,}")

    prepared_df, features, id_col = validate_and_prepare(
        df,
        horizon_days=args.prediction_horizon_days,
        outlier_quantile=args.outlier_quantile,
    )

    X = prepared_df[features]
    y = prepared_df["clv_target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        random_state=args.random_state,
    )

    model = make_regressor(args.random_state)
    model.fit(X_train, y_train)

    pred = model.predict(X_test)

    metrics = {
        "rows_used": int(len(prepared_df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "prediction_horizon_days": int(args.prediction_horizon_days),
        "outlier_quantile": float(args.outlier_quantile),
        "feature_count": int(len(features)),
        "features_used": features,
        "mae": float(mean_absolute_error(y_test, pred)),
        "rmse": rmse(y_test, pred),
        "r2": float(r2_score(y_test, pred)),
        "input_file": str(dataset_path),
        "id_column": id_col,
    }

    print("\nEvaluation metrics")
    for key in ["mae", "rmse", "r2"]:
        print(f"  {key.upper():<6}: {metrics[key]:,.4f}")

    importance_df = pd.DataFrame({
        "feature": features,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False)

    print("\nTop CLV drivers")
    print(importance_df.head(10).to_string(index=False))

    prepared_df["predicted_clv_180d"] = model.predict(X)
    scored_df = add_clv_tiers(prepared_df)
    scored_df = scored_df.sort_values("predicted_clv_180d", ascending=False)

    keep_cols = []
    if id_col:
        keep_cols.append(id_col)
    for col in OPTIONAL_HELPFUL_COLUMNS:
        if col in scored_df.columns:
            keep_cols.append(col)
    keep_cols += [
        "clv_target",
        "predicted_clv_180d",
        "predicted_clv_tier",
    ]
    keep_cols += [c for c in features if c not in keep_cols]

    scored_export = scored_df[keep_cols].copy()
    scored_export.to_csv(output_dir / "customer_clv_scored.csv", index=False)
    scored_export.head(args.top_n).to_csv(output_dir / "top_customers_by_predicted_clv.csv", index=False)

    save_feature_importance(importance_df, output_dir)
    save_distribution(scored_df, output_dir)
    save_actual_vs_pred(y_test, pred, output_dir)

    with open(output_dir / "clv_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    with open(output_dir / "run_summary.txt", "w", encoding="utf-8") as f:
        f.write("CUSTOMER LIFETIME VALUE MODEL SUMMARY\n")
        f.write("=" * 45 + "\n")
        f.write(f"Input file: {dataset_path}\n")
        f.write(f"Rows used: {metrics['rows_used']:,}\n")
        f.write(f"Features used ({len(features)}): {', '.join(features)}\n")
        f.write(f"MAE: {metrics['mae']:.4f}\n")
        f.write(f"RMSE: {metrics['rmse']:.4f}\n")
        f.write(f"R2: {metrics['r2']:.4f}\n\n")
        f.write("Top 10 CLV drivers:\n")
        f.write(importance_df.head(10).to_string(index=False))
        f.write("\n")

    joblib.dump(model, output_dir / "clv_xgboost_model.joblib")

    print("\nSaved outputs")
    for name in [
        "customer_clv_scored.csv",
        "top_customers_by_predicted_clv.csv",
        "clv_feature_importance.csv",
        "clv_feature_importance.png",
        "predicted_clv_distribution.png",
        "actual_vs_predicted_clv.png",
        "clv_metrics.json",
        "run_summary.txt",
        "clv_xgboost_model.joblib",
    ]:
        print(f"  - {output_dir / name}")

    print("\nDone.")


if __name__ == "__main__":
    main()
