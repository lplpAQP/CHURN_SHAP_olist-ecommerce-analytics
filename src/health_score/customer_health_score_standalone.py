# ==========================================================
# CUSTOMER HEALTH SCORE - STANDALONE CLI VERSION
# ==========================================================
# Usage examples:
#
# python Customer_Health_Score_standalone.py
#
# python Customer_Health_Score_standalone.py ^
#   --input-folder "<your_path>" ^
#   --model-path "<your_path>"
# ==========================================================

import os
import sys
import glob
import argparse
import warnings
import joblib
import numpy as np
import pandas as pd

from sklearn.preprocessing import MinMaxScaler

warnings.filterwarnings("ignore")


# ==========================================================
# DEFAULT PATHS
# ==========================================================
DEFAULT_INPUT_FOLDER = r"<your_path>"
DEFAULT_MODEL_PATH = r"<your_path>"


# ==========================================================
# REQUIRED COLUMNS FOR HEALTH SCORE
# ==========================================================
REQUIRED_BEHAVIOR_COLS = [
    "customer_unique_id",
    "recency_days",
    "orders_per_month",
    "avg_review_score",
    "avg_delivery_delay_days",
]


# ==========================================================
# ARGUMENTS
# ==========================================================
def parse_args():
    parser = argparse.ArgumentParser(
        description="Compute Customer Health Score from customer features and churn model."
    )

    parser.add_argument(
        "--input-folder",
        default=DEFAULT_INPUT_FOLDER,
        help="Root project folder. Default: <your_path>",
    )

    parser.add_argument(
        "--input-csv",
        default=None,
        help="Optional explicit path to customer input CSV. If omitted, script uses input-folder/<your_path>/customer_features_ml.csv",
    )

    parser.add_argument(
        "--model-path",
        default=DEFAULT_MODEL_PATH,
        help="Path to model folder or .joblib file. Default points to churn model run folder.",
    )

    parser.add_argument(
        "--output-dir",
        default=None,
        help="Optional explicit output directory. If omitted, script uses input-folder/<your_path>/customer_health_score",
    )

    return parser.parse_args()


# ==========================================================
# PATH HELPERS
# ==========================================================
def resolve_input_csv(input_folder: str, input_csv: str | None) -> str:
    if input_csv:
        if not os.path.exists(input_csv):
            raise FileNotFoundError(f"Input CSV not found: {input_csv}")
        return input_csv

    candidate = os.path.join(
        input_folder,
        "Face_2_Python",
        "Inputs",
        "customer_features_ml.csv"
    )

    if os.path.exists(candidate):
        return candidate

    # fallback: search for likely CSVs
    pattern = os.path.join(input_folder, "**", "customer_features_ml.csv")
    matches = glob.glob(pattern, recursive=True)
    if matches:
        return matches[0]

    raise FileNotFoundError(
        "Could not locate input CSV automatically.\n"
        "Expected something like:\n"
        f"{candidate}\n"
        "Use --input-csv to pass it explicitly."
    )


def resolve_output_dir(input_folder: str, output_dir: str | None) -> str:
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        return output_dir

    candidate = os.path.join(
        input_folder,
        "Face_2_Python",
        "Outputs",
        "customer_health_score"
    )
    os.makedirs(candidate, exist_ok=True)
    return candidate


def resolve_model_file(model_path: str) -> str:
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model path not found: {model_path}")

    # If user passed the actual file
    if os.path.isfile(model_path):
        if model_path.lower().endswith(".joblib"):
            return model_path
        raise ValueError(f"Model file is not a .joblib file: {model_path}")

    # If user passed a folder, try common names first
    common_names = [
        "xgb_churn_model_bundle.joblib",
        "churn_model_bundle.joblib",
        "model_bundle.joblib",
        "xgb_model_bundle.joblib",
        "xgb_model.joblib",
    ]

    for name in common_names:
        candidate = os.path.join(model_path, name)
        if os.path.exists(candidate):
            return candidate

    # Otherwise take the first .joblib in the folder
    joblib_files = glob.glob(os.path.join(model_path, "*.joblib"))
    if joblib_files:
        # if multiple, choose latest modified
        joblib_files = sorted(joblib_files, key=os.path.getmtime, reverse=True)
        return joblib_files[0]

    raise FileNotFoundError(
        f"No .joblib model file found inside folder: {model_path}"
    )


# ==========================================================
# DATA HELPERS
# ==========================================================
def load_data(file_path: str) -> pd.DataFrame:
    df = pd.read_csv(file_path)

    missing = [col for col in REQUIRED_BEHAVIOR_COLS if col not in df.columns]
    if missing:
        raise ValueError(
            f"Missing required columns in input CSV: {missing}\n"
            f"Available columns: {list(df.columns)}"
        )

    return df


def prepare_numeric_columns(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    for col in columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def load_model_bundle(model_file: str):
    bundle = joblib.load(model_file)

    # Support different save formats
    if isinstance(bundle, dict):
        model = bundle.get("model", None)
        feature_columns = bundle.get("feature_columns", None)
        scaler = bundle.get("scaler", None)
    else:
        model = bundle
        feature_columns = None
        scaler = None

    if model is None:
        raise ValueError(
            "Loaded joblib file but could not find a model object."
        )

    return {
        "model": model,
        "feature_columns": feature_columns,
        "scaler": scaler,
    }


# ==========================================================
# CHURN PREDICTION
# ==========================================================
def compute_churn_probability(df: pd.DataFrame, model_bundle: dict) -> pd.DataFrame:
    """
    Build the exact feature matrix expected by the trained churn model.
    Fixes:
      - removes churn_flag if present
      - creates missing indicator columns
      - fills missing values
      - reorders columns to exact training order
    """
    model = model_bundle["model"]
    saved_scaler = model_bundle.get("scaler", None)

    # Exact feature order from the trained model
    expected_features = [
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
        "avg_review_score_missing",
        "avg_delivery_delay_days_missing",
    ]

    work_df = df.copy()

    # --------------------------------------------------
    # Remove leakage / non-training columns
    # --------------------------------------------------
    if "churn_flag" in work_df.columns:
        work_df = work_df.drop(columns=["churn_flag"])

    # --------------------------------------------------
    # Create missing-indicator columns BEFORE filling nulls
    # --------------------------------------------------
    if "avg_review_score" not in work_df.columns:
        raise ValueError("Missing required column: avg_review_score")

    if "avg_delivery_delay_days" not in work_df.columns:
        raise ValueError("Missing required column: avg_delivery_delay_days")

    work_df["avg_review_score_missing"] = work_df["avg_review_score"].isna().astype(int)
    work_df["avg_delivery_delay_days_missing"] = work_df["avg_delivery_delay_days"].isna().astype(int)

    # --------------------------------------------------
    # Validate feature presence
    # --------------------------------------------------
    missing_features = [c for c in expected_features if c not in work_df.columns]
    if missing_features:
        raise ValueError(
            "The following required model features are missing from input data:\n"
            f"{missing_features}\n\n"
            f"Available columns are:\n{list(work_df.columns)}"
        )

    # --------------------------------------------------
    # Build X in exact order expected by model
    # --------------------------------------------------
    X = work_df[expected_features].copy()

    # Convert to numeric and fill missing values
    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    # Fill core numeric columns
    for col in X.columns:
        if col.endswith("_missing"):
            X[col] = X[col].fillna(0)
        else:
            median_val = X[col].median()
            if pd.isna(median_val):
                median_val = 0
            X[col] = X[col].fillna(median_val)

    # Make sure missing flags are integers
    X["avg_review_score_missing"] = X["avg_review_score_missing"].astype(int)
    X["avg_delivery_delay_days_missing"] = X["avg_delivery_delay_days_missing"].astype(int)

    # Optional saved scaler
    if saved_scaler is not None:
        X_model = saved_scaler.transform(X)
    else:
        X_model = X

    # Predict probability
    df["churn_probability"] = model.predict_proba(X_model)[:, 1]
    return df

# ==========================================================
# HEALTH SCORE
# ==========================================================
def compute_customer_health_score(df: pd.DataFrame) -> pd.DataFrame:
    behavior_cols = [
        "recency_days",
        "orders_per_month",
        "avg_review_score",
        "avg_delivery_delay_days"
    ]

    df = prepare_numeric_columns(df, behavior_cols)

    for col in behavior_cols:
        df[col] = df[col].fillna(df[col].median())

    # Base health from churn probability
    df["health_model_score"] = (1 - df["churn_probability"]) * 100

    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(df[behavior_cols])

    scaled_df = pd.DataFrame(
        scaled,
        columns=[
            "recency_scaled",
            "frequency_scaled",
            "review_scaled",
            "delivery_scaled"
        ],
        index=df.index
    )

    df = pd.concat([df, scaled_df], axis=1)

    # Positive health signals
    df["recency_health"] = 1 - df["recency_scaled"]
    df["delivery_health"] = 1 - df["delivery_scaled"]
    df["frequency_health"] = df["frequency_scaled"]
    df["review_health"] = df["review_scaled"]

    # Final health score
    df["customer_health_score"] = (
        0.50 * df["health_model_score"] +
        20 * df["recency_health"] +
        15 * df["frequency_health"] +
        10 * df["review_health"] +
        5 * df["delivery_health"]
    ).clip(0, 100)

    return df


def health_segment(score: float) -> str:
    if score >= 80:
        return "Healthy"
    elif score >= 60:
        return "Stable"
    elif score >= 40:
        return "Watch"
    elif score >= 20:
        return "At Risk"
    else:
        return "Critical"


def build_summary(df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        df.groupby("health_segment", dropna=False)
        .agg(
            customers=("customer_unique_id", "count"),
            avg_health_score=("customer_health_score", "mean"),
            avg_churn_probability=("churn_probability", "mean"),
            avg_recency_days=("recency_days", "mean"),
            avg_orders_per_month=("orders_per_month", "mean"),
            avg_review_score=("avg_review_score", "mean"),
            avg_delivery_delay_days=("avg_delivery_delay_days", "mean"),
        )
        .reset_index()
        .sort_values("avg_health_score", ascending=False)
    )

    summary["avg_health_score"] = summary["avg_health_score"].round(2)
    summary["avg_churn_probability"] = summary["avg_churn_probability"].round(4)
    summary["avg_recency_days"] = summary["avg_recency_days"].round(2)
    summary["avg_orders_per_month"] = summary["avg_orders_per_month"].round(4)
    summary["avg_review_score"] = summary["avg_review_score"].round(2)
    summary["avg_delivery_delay_days"] = summary["avg_delivery_delay_days"].round(2)

    return summary


def save_outputs(df: pd.DataFrame, summary: pd.DataFrame, output_dir: str):
    detail_path = os.path.join(output_dir, "customer_health_scores.csv")
    summary_path = os.path.join(output_dir, "customer_health_segment_summary.csv")

    df.to_csv(detail_path, index=False)
    summary.to_csv(summary_path, index=False)

    print("\nSaved files:")
    print(f"  Detail : {detail_path}")
    print(f"  Summary: {summary_path}")


# ==========================================================
# MAIN
# ==========================================================
def main():
    args = parse_args()

    input_csv = resolve_input_csv(args.input_folder, args.input_csv)
    output_dir = resolve_output_dir(args.input_folder, args.output_dir)
    model_file = resolve_model_file(args.model_path)

    print("==================================================")
    print("CUSTOMER HEALTH SCORE")
    print("==================================================")
    print(f"Input folder : {args.input_folder}")
    print(f"Input CSV    : {input_csv}")
    print(f"Model path   : {args.model_path}")
    print(f"Model file   : {model_file}")
    print(f"Output dir   : {output_dir}")
    print("==================================================")

    df = load_data(input_csv)
    model_bundle = load_model_bundle(model_file)

    df = compute_churn_probability(df, model_bundle)
    df = compute_customer_health_score(df)

    df["health_segment"] = df["customer_health_score"].apply(health_segment)
    summary = build_summary(df)

    print("\nSample output:")
    preview_cols = [
        "customer_unique_id",
        "churn_probability",
        "customer_health_score",
        "health_segment"
    ]
    print(df[preview_cols].head(10))

    print("\nSegment summary:")
    print(summary)

    save_outputs(df, summary, output_dir)
    print("\nDone.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\nERROR: {e}")
        sys.exit(1)