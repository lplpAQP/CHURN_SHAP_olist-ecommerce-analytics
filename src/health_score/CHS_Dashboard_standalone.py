# ==========================================================
# CHS DASHBOARD - STANDALONE POWERSHELL/CLI VERSION
# ==========================================================
# Purpose:
#   Build a Customer Health Score dashboard from:
#     - customer_health_scores.csv
#     - customer_health_segment_summary.csv (optional)
#
# Default folder:
#   <your_path>\customer_health_score
#
# Outputs:
#   - chs_dashboard_overview.png
#   - chs_score_distribution.png
#   - chs_segment_counts.png
#   - chs_churn_by_segment.png
#   - chs_behavior_by_segment.png
#   - chs_kpi_summary.csv
#
# PowerShell example:
# python "<your_path>\CHS_Dashboard_standalone.py" `
#   --output-folder "<your_path>\customer_health_score"
# ==========================================================

import os
import sys
import argparse
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

DEFAULT_OUTPUT_FOLDER = r"<your_path>\customer_health_score"


# ----------------------------------------------------------
# ARGUMENTS
# ----------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(
        description="Build Customer Health Score dashboard from CSV outputs."
    )

    parser.add_argument(
        "--output-folder",
        default=DEFAULT_OUTPUT_FOLDER,
        help="Folder containing customer_health_scores.csv and where dashboard outputs will be saved."
    )

    parser.add_argument(
        "--scores-file",
        default=None,
        help="Optional explicit path to customer_health_scores.csv"
    )

    parser.add_argument(
        "--summary-file",
        default=None,
        help="Optional explicit path to customer_health_segment_summary.csv"
    )

    return parser.parse_args()


# ----------------------------------------------------------
# PATH RESOLUTION
# ----------------------------------------------------------
def resolve_scores_file(output_folder, scores_file=None):
    if scores_file:
        if not os.path.exists(scores_file):
            raise FileNotFoundError(f"Scores file not found: {scores_file}")
        return scores_file

    candidate = os.path.join(output_folder, "customer_health_scores.csv")
    if not os.path.exists(candidate):
        raise FileNotFoundError(
            f"Could not find customer_health_scores.csv in: {output_folder}"
        )
    return candidate


def resolve_summary_file(output_folder, summary_file=None):
    if summary_file:
        if not os.path.exists(summary_file):
            raise FileNotFoundError(f"Summary file not found: {summary_file}")
        return summary_file

    candidate = os.path.join(output_folder, "customer_health_segment_summary.csv")
    if os.path.exists(candidate):
        return candidate
    return None


# ----------------------------------------------------------
# LOAD DATA
# ----------------------------------------------------------
def load_data(scores_path, summary_path=None):
    df = pd.read_csv(scores_path)

    required_cols = [
        "customer_unique_id",
        "customer_health_score",
        "health_segment",
        "churn_probability",
    ]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(
            f"Missing required columns in score file: {missing}\n"
            f"Available columns: {list(df.columns)}"
        )

    summary_df = pd.read_csv(summary_path) if summary_path else None
    return df, summary_df


# ----------------------------------------------------------
# PREP
# ----------------------------------------------------------
def prep_data(df):
    numeric_cols = [
        "customer_health_score",
        "churn_probability",
        "recency_days",
        "orders_per_month",
        "avg_review_score",
        "avg_delivery_delay_days",
    ]

    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    segment_order = ["Healthy", "Stable", "Watch", "At Risk", "Critical"]
    df["health_segment"] = pd.Categorical(
        df["health_segment"],
        categories=segment_order,
        ordered=True
    )

    return df


# ----------------------------------------------------------
# KPI SUMMARY
# ----------------------------------------------------------
def build_kpis(df):
    total_customers = len(df)
    avg_health = df["customer_health_score"].mean()
    median_health = df["customer_health_score"].median()
    avg_churn = df["churn_probability"].mean()

    healthy_count = (df["health_segment"] == "Healthy").sum()
    stable_count = (df["health_segment"] == "Stable").sum()
    watch_count = (df["health_segment"] == "Watch").sum()
    risk_count = (df["health_segment"] == "At Risk").sum()
    critical_count = (df["health_segment"] == "Critical").sum()

    at_risk_plus_critical = risk_count + critical_count
    watch_plus = watch_count + risk_count + critical_count

    kpis = pd.DataFrame({
        "metric": [
            "total_customers",
            "avg_customer_health_score",
            "median_customer_health_score",
            "avg_churn_probability",
            "healthy_customers",
            "stable_customers",
            "watch_customers",
            "at_risk_customers",
            "critical_customers",
            "at_risk_plus_critical_customers",
            "watch_or_worse_customers",
            "healthy_share_pct",
            "stable_share_pct",
            "watch_share_pct",
            "at_risk_share_pct",
            "critical_share_pct",
        ],
        "value": [
            total_customers,
            round(avg_health, 4),
            round(median_health, 4),
            round(avg_churn, 6),
            healthy_count,
            stable_count,
            watch_count,
            risk_count,
            critical_count,
            at_risk_plus_critical,
            watch_plus,
            round((healthy_count / total_customers) * 100, 2) if total_customers else 0,
            round((stable_count / total_customers) * 100, 2) if total_customers else 0,
            round((watch_count / total_customers) * 100, 2) if total_customers else 0,
            round((risk_count / total_customers) * 100, 2) if total_customers else 0,
            round((critical_count / total_customers) * 100, 2) if total_customers else 0,
        ]
    })

    return kpis


# ----------------------------------------------------------
# CHARTS
# ----------------------------------------------------------
def save_score_distribution(df, out_folder):
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(df["customer_health_score"].dropna(), bins=20)
    ax.set_title("Customer Health Score Distribution")
    ax.set_xlabel("Customer Health Score")
    ax.set_ylabel("Customers")
    plt.tight_layout()

    path = os.path.join(out_folder, "chs_score_distribution.png")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def save_segment_counts(df, out_folder):
    counts = df["health_segment"].value_counts().sort_index()

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(counts.index.astype(str), counts.values)
    ax.set_title("Customer Count by Health Segment")
    ax.set_xlabel("Health Segment")
    ax.set_ylabel("Customers")

    for bar, value in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value,
            f"{int(value):,}",
            ha="center",
            va="bottom"
        )

    plt.tight_layout()
    path = os.path.join(out_folder, "chs_segment_counts.png")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def save_churn_by_segment(df, out_folder):
    churn_seg = (
        df.groupby("health_segment", observed=False)["churn_probability"]
        .mean()
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(churn_seg["health_segment"].astype(str), churn_seg["churn_probability"])
    ax.set_title("Average Churn Probability by Health Segment")
    ax.set_xlabel("Health Segment")
    ax.set_ylabel("Average Churn Probability")

    for bar, value in zip(bars, churn_seg["churn_probability"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value,
            f"{value:.3f}",
            ha="center",
            va="bottom"
        )

    plt.tight_layout()
    path = os.path.join(out_folder, "chs_churn_by_segment.png")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def save_behavior_by_segment(df, out_folder):
    cols = [
        c for c in [
            "recency_days",
            "orders_per_month",
            "avg_review_score",
            "avg_delivery_delay_days"
        ]
        if c in df.columns
    ]

    if not cols:
        return None

    grouped = df.groupby("health_segment", observed=False)[cols].mean()

    fig, ax = plt.subplots(figsize=(12, 7))

    x = np.arange(len(grouped.index))
    width = 0.18 if len(cols) >= 4 else 0.25

    for i, col in enumerate(cols):
        ax.bar(x + i * width, grouped[col].values, width=width, label=col)

    ax.set_xticks(x + width * (len(cols) - 1) / 2)
    ax.set_xticklabels(grouped.index.astype(str))
    ax.set_title("Average Behavior Metrics by Health Segment")
    ax.set_xlabel("Health Segment")
    ax.set_ylabel("Average Value")
    ax.legend()

    plt.tight_layout()
    path = os.path.join(out_folder, "chs_behavior_by_segment.png")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def save_dashboard_overview(df, out_folder):
    segment_counts = df["health_segment"].value_counts().sort_index()
    churn_seg = (
        df.groupby("health_segment", observed=False)["churn_probability"]
        .mean()
        .reset_index()
    )

    fig = plt.figure(figsize=(16, 10))

    ax1 = plt.subplot(2, 2, 1)
    ax1.hist(df["customer_health_score"].dropna(), bins=20)
    ax1.set_title("Customer Health Score Distribution")
    ax1.set_xlabel("Health Score")
    ax1.set_ylabel("Customers")

    ax2 = plt.subplot(2, 2, 2)
    ax2.bar(segment_counts.index.astype(str), segment_counts.values)
    ax2.set_title("Segment Counts")
    ax2.set_xlabel("Health Segment")
    ax2.set_ylabel("Customers")

    ax3 = plt.subplot(2, 2, 3)
    ax3.bar(churn_seg["health_segment"].astype(str), churn_seg["churn_probability"])
    ax3.set_title("Average Churn Probability by Segment")
    ax3.set_xlabel("Health Segment")
    ax3.set_ylabel("Avg Churn Probability")

    ax4 = plt.subplot(2, 2, 4)
    avg_health = (
        df.groupby("health_segment", observed=False)["customer_health_score"]
        .mean()
        .reset_index()
    )
    ax4.bar(avg_health["health_segment"].astype(str), avg_health["customer_health_score"])
    ax4.set_title("Average Health Score by Segment")
    ax4.set_xlabel("Health Segment")
    ax4.set_ylabel("Avg Health Score")

    plt.tight_layout()
    path = os.path.join(out_folder, "chs_dashboard_overview.png")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


# ----------------------------------------------------------
# MAIN
# ----------------------------------------------------------
def main():
    args = parse_args()

    output_folder = args.output_folder
    os.makedirs(output_folder, exist_ok=True)

    scores_path = resolve_scores_file(output_folder, args.scores_file)
    summary_path = resolve_summary_file(output_folder, args.summary_file)

    print("==================================================")
    print("CUSTOMER HEALTH SCORE DASHBOARD")
    print("==================================================")
    print(f"Output folder : {output_folder}")
    print(f"Scores file   : {scores_path}")
    print(f"Summary file  : {summary_path if summary_path else 'Not provided / not found'}")
    print("==================================================")

    df, summary_df = load_data(scores_path, summary_path)
    df = prep_data(df)

    kpis = build_kpis(df)
    kpi_path = os.path.join(output_folder, "chs_kpi_summary.csv")
    kpis.to_csv(kpi_path, index=False)

    saved_files = []
    saved_files.append(save_dashboard_overview(df, output_folder))
    saved_files.append(save_score_distribution(df, output_folder))
    saved_files.append(save_segment_counts(df, output_folder))
    saved_files.append(save_churn_by_segment(df, output_folder))

    behavior_chart = save_behavior_by_segment(df, output_folder)
    if behavior_chart:
        saved_files.append(behavior_chart)

    if summary_df is not None:
        summary_export = os.path.join(output_folder, "chs_segment_summary_copy.csv")
        summary_df.to_csv(summary_export, index=False)
        saved_files.append(summary_export)

    saved_files.append(kpi_path)

    print("\nSaved outputs:")
    for file in saved_files:
        print(f"  {file}")

    print("\nDone.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\nERROR: {e}")
        sys.exit(1)