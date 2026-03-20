# ==========================================================
# CUSTOMER SEGMENTATION MODEL - STANDALONE
# ==========================================================
# Purpose:
#   Run customer segmentation before CLV modeling using a standalone script.
#
# What it does:
#   1) Loads customer-level data from a CSV file
#   2) Creates missing features when possible
#   3) Scales selected variables
#   4) Finds the elbow curve
#   5) Trains a final KMeans segmentation model
#   6) Saves outputs to:
#      <your_path>\customer_segmentation
#
# Example PowerShell:
#   python "<your_path>\customer_segmentation_model_standalone.py" `
#       --input "<your_path>\customer_features_ml.csv"
#
# If --input is omitted, the script will try a few common default paths.
# ==========================================================

import os
import json
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


# ----------------------------------------------------------
# CONFIG
# ----------------------------------------------------------

OUTPUT_DIR = Path(
    r"<your_path>\customer_segmentation"
)

DEFAULT_INPUT_CANDIDATES = [
    Path(r"<your_path>\customer_features_ml.csv"),
    Path(r"<your_path>\customer_features.csv"),
    Path(r"<your_path>\customer_features_ml.csv"),
    Path(r"<your_path>\customer_features.csv"),
]

SEG_FEATURES = [
    "order_count",
    "orders_per_month",
    "recency_days",
    "total_spent",
    "avg_order_value",
    "spend_per_order",
    "product_diversity",
    "avg_review_score",
    "avg_days_between_orders",
    "order_interval_variability",
    "customer_lifetime_days",
]


# ----------------------------------------------------------
# HELPERS
# ----------------------------------------------------------

def ensure_output_dir() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Standalone customer segmentation model"
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Path to input CSV file with customer features"
    )
    parser.add_argument(
        "--clusters",
        type=int,
        default=4,
        help="Final number of clusters for KMeans (default: 4)"
    )
    return parser.parse_args()


def resolve_input_path(user_input: str | None) -> Path:
    if user_input:
        path = Path(user_input)
        if not path.exists():
            raise FileNotFoundError(f"Input file not found: {path}")
        return path

    for candidate in DEFAULT_INPUT_CANDIDATES:
        if candidate.exists():
            return candidate

    searched = "\n".join(str(p) for p in DEFAULT_INPUT_CANDIDATES)
    raise FileNotFoundError(
        "No input file was provided and none of the default files were found.\n"
        "Searched these paths:\n"
        f"{searched}\n\n"
        "Run with:\n"
        'python customer_segmentation_model_standalone.py --input "FULL_PATH_TO_FILE.csv"'
    )


def load_data(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()

    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix in [".xlsx", ".xls"]:
        return pd.read_excel(path)

    raise ValueError(
        f"Unsupported file type: {suffix}. Supported: .csv, .parquet, .xlsx, .xls"
    )


def safe_numeric(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    for col in columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def create_missing_features(df: pd.DataFrame) -> pd.DataFrame:
    # Convert likely numeric columns
    numeric_candidates = [
        "order_count",
        "recency_days",
        "total_spent",
        "avg_order_value",
        "product_diversity",
        "avg_review_score",
        "avg_days_between_orders",
        "min_days_between_orders",
        "max_days_between_orders",
        "order_interval_variability",
        "avg_installments",
        "days_since_last_order",
        "gap_ratio",
        "gap_acceleration",
        "customer_lifetime_days",
        "spend_per_order",
        "orders_per_month",
    ]
    df = safe_numeric(df, numeric_candidates)

    # Parse dates if available
    for date_col in ["first_order", "last_order"]:
        if date_col in df.columns:
            df[date_col] = pd.to_datetime(df[date_col], errors="coerce")

    # Create spend_per_order
    if "spend_per_order" not in df.columns:
        if "total_spent" in df.columns and "order_count" in df.columns:
            df["spend_per_order"] = np.where(
                df["order_count"].fillna(0) > 0,
                df["total_spent"].fillna(0) / df["order_count"].replace(0, np.nan),
                0
            )
            df["spend_per_order"] = df["spend_per_order"].replace([np.inf, -np.inf], np.nan).fillna(0)

    # Create customer_lifetime_days
    if "customer_lifetime_days" not in df.columns:
        if "first_order" in df.columns and "last_order" in df.columns:
            df["customer_lifetime_days"] = (
                df["last_order"] - df["first_order"]
            ).dt.days
            df["customer_lifetime_days"] = df["customer_lifetime_days"].clip(lower=0).fillna(0)

    # Create orders_per_month
    if "orders_per_month" not in df.columns:
        if "order_count" in df.columns and "customer_lifetime_days" in df.columns:
            active_months = np.maximum(df["customer_lifetime_days"].fillna(0) / 30.0, 1.0)
            df["orders_per_month"] = df["order_count"].fillna(0) / active_months

    # Create order_interval_variability if absent
    if "order_interval_variability" not in df.columns:
        if "max_days_between_orders" in df.columns and "min_days_between_orders" in df.columns:
            df["order_interval_variability"] = (
                df["max_days_between_orders"].fillna(0) - df["min_days_between_orders"].fillna(0)
            )

    # Fallback for recency_days using days_since_last_order
    if "recency_days" not in df.columns and "days_since_last_order" in df.columns:
        df["recency_days"] = df["days_since_last_order"]

    # Fill still-missing feature columns with 0 if they are absent
    for col in SEG_FEATURES:
        if col not in df.columns:
            df[col] = 0

    # Clean feature values
    df = safe_numeric(df, SEG_FEATURES)
    df[SEG_FEATURES] = df[SEG_FEATURES].replace([np.inf, -np.inf], np.nan).fillna(0)

    return df


def save_elbow_plot(k_values, inertia_values, output_path: Path) -> None:
    plt.figure(figsize=(8, 5))
    plt.plot(k_values, inertia_values, marker="o")
    plt.title("Elbow Method for Optimal Clusters")
    plt.xlabel("Number of Clusters")
    plt.ylabel("Inertia")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()


def save_scatter_plot(df: pd.DataFrame, output_path: Path) -> None:
    plt.figure(figsize=(8, 6))

    unique_segments = sorted(df["customer_segment"].dropna().unique())
    for seg in unique_segments:
        segment_df = df[df["customer_segment"] == seg]
        plt.scatter(
            segment_df["orders_per_month"],
            segment_df["total_spent"],
            label=f"Segment {seg}",
            alpha=0.7
        )

    plt.title("Customer Segments")
    plt.xlabel("Orders per Month")
    plt.ylabel("Total Spend")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()


def build_segment_labels(segment_profile: pd.DataFrame) -> dict:
    """
    Simple rule-based naming after clustering, based on average spend, order frequency, and recency.
    """
    profile = segment_profile.copy()

    spend_rank = profile["total_spent"].rank(method="dense", ascending=False)
    freq_rank = profile["orders_per_month"].rank(method="dense", ascending=False)
    recency_rank = profile["recency_days"].rank(method="dense", ascending=True)  # lower recency is better

    labels = {}
    for seg in profile.index:
        s = spend_rank.loc[seg]
        f = freq_rank.loc[seg]
        r = recency_rank.loc[seg]

        if s <= 1.5 and f <= 1.5 and r <= 2:
            label = "High Value Loyal"
        elif s <= 2 and r >= 3:
            label = "High Value At Risk"
        elif f <= 2 and s > 2:
            label = "Frequent Low Spend"
        elif r <= 2 and f > 2 and s > 2:
            label = "Recent Emerging"
        else:
            label = "Standard"

        labels[int(seg)] = label

    return labels


def main():
    args = parse_args()
    ensure_output_dir()

    input_path = resolve_input_path(args.input)
    print(f"[INFO] Loading data from: {input_path}")

    df = load_data(input_path)
    print(f"[INFO] Input shape: {df.shape}")

    customer_id_col = None
    for col in ["customer_unique_id", "customer_id"]:
        if col in df.columns:
            customer_id_col = col
            break

    df = create_missing_features(df)

    # ------------------------------------------------------
    # 1) SELECT FEATURES
    # ------------------------------------------------------
    X_seg = df[SEG_FEATURES].copy().fillna(0)

    # ------------------------------------------------------
    # 2) SCALE FEATURES
    # ------------------------------------------------------
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_seg)

    # ------------------------------------------------------
    # 3) FIND ELBOW METHOD
    # ------------------------------------------------------
    inertia = []
    k_values = list(range(2, 11))

    for k in k_values:
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        model.fit(X_scaled)
        inertia.append(float(model.inertia_))

    save_elbow_plot(
        k_values=k_values,
        inertia_values=inertia,
        output_path=OUTPUT_DIR / "elbow_method.png"
    )

    # ------------------------------------------------------
    # 4) TRAIN FINAL MODEL
    # ------------------------------------------------------
    kmeans = KMeans(n_clusters=args.clusters, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(X_scaled)
    df["customer_segment"] = clusters

    # ------------------------------------------------------
    # 5) EVALUATE
    # ------------------------------------------------------
    silhouette = float(silhouette_score(X_scaled, clusters))

    # ------------------------------------------------------
    # 6) SEGMENT PROFILES
    # ------------------------------------------------------
    segment_profile = df.groupby("customer_segment")[SEG_FEATURES].mean().round(4)

    # Segment labels
    segment_name_map = build_segment_labels(segment_profile)
    df["segment_name"] = df["customer_segment"].map(segment_name_map)

    segment_profile_named = segment_profile.copy()
    segment_profile_named["segment_name"] = [
        segment_name_map.get(int(idx), f"Segment {idx}")
        for idx in segment_profile_named.index
    ]

    # ------------------------------------------------------
    # 7) SEGMENT SIZE
    # ------------------------------------------------------
    segment_sizes = (
        df.groupby(["customer_segment", "segment_name"])
        .size()
        .reset_index(name="customer_count")
        .sort_values("customer_count", ascending=False)
    )

    # ------------------------------------------------------
    # 8) VISUALIZE SEGMENTS
    # ------------------------------------------------------
    save_scatter_plot(df, OUTPUT_DIR / "customer_segments_scatter.png")

    # ------------------------------------------------------
    # 9) SAVE OUTPUTS
    # ------------------------------------------------------
    segmented_output_cols = []

    if customer_id_col:
        segmented_output_cols.append(customer_id_col)

    segmented_output_cols += SEG_FEATURES + ["customer_segment", "segment_name"]

    # keep only unique existing columns
    segmented_output_cols = [c for i, c in enumerate(segmented_output_cols) if c in df.columns and c not in segmented_output_cols[:i]]

    df[segmented_output_cols].to_csv(
        OUTPUT_DIR / "segmented_customers.csv", index=False
    )

    segment_profile_named.to_csv(
        OUTPUT_DIR / "segment_profile.csv", index=True
    )

    segment_sizes.to_csv(
        OUTPUT_DIR / "segment_sizes.csv", index=False
    )

    metrics = {
        "input_file": str(input_path),
        "output_dir": str(OUTPUT_DIR),
        "n_rows": int(df.shape[0]),
        "n_columns": int(df.shape[1]),
        "n_clusters": int(args.clusters),
        "silhouette_score": silhouette,
        "features_used": SEG_FEATURES,
        "segment_name_map": segment_name_map,
        "inertia_by_k": {str(k): float(v) for k, v in zip(k_values, inertia)},
    }

    with open(OUTPUT_DIR / "segmentation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)

    model_bundle = {
        "model_type": "customer_segmentation_kmeans",
        "kmeans_model": kmeans,
        "scaler": scaler,
        "features": SEG_FEATURES,
        "segment_name_map": segment_name_map,
        "input_file": str(input_path),
    }
    joblib.dump(
        model_bundle,
        OUTPUT_DIR / "customer_segmentation_model_bundle.joblib"
    )

    # ------------------------------------------------------
    # 10) SAVE TEXT SUMMARY
    # ------------------------------------------------------
    summary_lines = []
    summary_lines.append("CUSTOMER SEGMENTATION SUMMARY")
    summary_lines.append("=" * 60)
    summary_lines.append(f"Input file: {input_path}")
    summary_lines.append(f"Output folder: {OUTPUT_DIR}")
    summary_lines.append(f"Rows processed: {df.shape[0]}")
    summary_lines.append(f"Clusters: {args.clusters}")
    summary_lines.append(f"Silhouette Score: {silhouette:.4f}")
    summary_lines.append("")
    summary_lines.append("Features used:")
    for feat in SEG_FEATURES:
        summary_lines.append(f" - {feat}")
    summary_lines.append("")
    summary_lines.append("Segment names:")
    for seg_id, seg_name in sorted(segment_name_map.items()):
        summary_lines.append(f" - Segment {seg_id}: {seg_name}")
    summary_lines.append("")
    summary_lines.append("Segment sizes:")
    for _, row in segment_sizes.iterrows():
        summary_lines.append(
            f" - Segment {int(row['customer_segment'])} ({row['segment_name']}): {int(row['customer_count'])}"
        )
    summary_lines.append("")
    summary_lines.append("Average profile by segment:")
    summary_lines.append(segment_profile_named.to_string())

    with open(OUTPUT_DIR / "segmentation_summary.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(summary_lines))

    # ------------------------------------------------------
    # 11) PRINT RESULTS
    # ------------------------------------------------------
    print("\n[INFO] Customer segmentation completed successfully.")
    print(f"[INFO] Silhouette Score: {silhouette:.4f}")
    print(f"[INFO] Output folder: {OUTPUT_DIR}")
    print("\n[INFO] Segment Profiles:")
    print(segment_profile_named)
    print("\n[INFO] Segment Sizes:")
    print(segment_sizes.to_string(index=False))


if __name__ == "__main__":
    main()