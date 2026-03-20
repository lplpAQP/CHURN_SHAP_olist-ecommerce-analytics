import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


DEFAULT_OUTPUT_DIR = r"<your_path>\customer_live_value"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Standalone CLV vs Churn Risk visualization for Olist customer analytics."
    )
    parser.add_argument(
        "--input-path",
        type=str,
        default=None,
        help="Single file containing both customer_unique_id, churn_probability, and predicted_clv_180d."
    )
    parser.add_argument(
        "--clv-path",
        type=str,
        default=None,
        help="CLV scored file path (for example customer_clv_scored.csv)."
    )
    parser.add_argument(
        "--churn-path",
        type=str,
        default=None,
        help="Churn scored file path containing customer_unique_id and churn_probability."
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where output charts and summary files will be saved."
    )
    parser.add_argument(
        "--id-column",
        type=str,
        default="customer_unique_id",
        help="Customer identifier column used for merging."
    )
    return parser.parse_args()



def load_table(path_str: str) -> pd.DataFrame:
    path = Path(path_str)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in [".xlsx", ".xls"]:
        return pd.read_excel(path)
    if suffix == ".parquet":
        return pd.read_parquet(path)

    raise ValueError(
        f"Unsupported file type for {path}. Use .csv, .xlsx, .xls, or .parquet"
    )



def find_column(df: pd.DataFrame, candidates):
    lower_map = {c.lower(): c for c in df.columns}
    for candidate in candidates:
        if candidate.lower() in lower_map:
            return lower_map[candidate.lower()]
    return None



def build_input_dataframe(args):
    required_cols = [args.id_column, "churn_probability", "predicted_clv_180d"]

    if args.input_path:
        df = load_table(args.input_path)
        missing = [c for c in required_cols if c not in df.columns]
        if not missing:
            return df.copy()

        # Try fuzzy name matching before failing
        id_col = find_column(df, [args.id_column, "customer_id", "customer_unique_id"])
        churn_col = find_column(df, ["churn_probability", "churn_prob", "predicted_churn_probability"])
        clv_col = find_column(df, ["predicted_clv_180d", "predicted_clv", "clv_180d", "clv_score"])
        if id_col and churn_col and clv_col:
            out = df[[id_col, churn_col, clv_col]].copy()
            out.columns = [args.id_column, "churn_probability", "predicted_clv_180d"]
            return out

        raise ValueError(
            f"The input file must contain {required_cols}. Missing: {missing}"
        )

    if args.clv_path and args.churn_path:
        clv_df = load_table(args.clv_path)
        churn_df = load_table(args.churn_path)

        clv_id = find_column(clv_df, [args.id_column, "customer_unique_id", "customer_id"])
        clv_value = find_column(clv_df, ["predicted_clv_180d", "predicted_clv", "clv_180d", "clv_score"])
        churn_id = find_column(churn_df, [args.id_column, "customer_unique_id", "customer_id"])
        churn_value = find_column(churn_df, ["churn_probability", "churn_prob", "predicted_churn_probability"])

        if not clv_id or not clv_value:
            raise ValueError("CLV file must contain an ID column and predicted_clv_180d.")
        if not churn_id or not churn_value:
            raise ValueError("Churn file must contain an ID column and churn_probability.")

        clv_use = clv_df[[clv_id, clv_value]].copy()
        churn_use = churn_df[[churn_id, churn_value]].copy()
        clv_use.columns = [args.id_column, "predicted_clv_180d"]
        churn_use.columns = [args.id_column, "churn_probability"]

        merged = pd.merge(clv_use, churn_use, on=args.id_column, how="inner")
        return merged

    raise ValueError(
        "Provide either --input-path with both columns, or both --clv-path and --churn-path."
    )



def assign_quadrants(df: pd.DataFrame) -> tuple[pd.DataFrame, float, float]:
    churn_threshold = float(df["churn_probability"].median())
    clv_threshold = float(df["predicted_clv_180d"].median())

    def label_row(row):
        high_risk = row["churn_probability"] >= churn_threshold
        high_value = row["predicted_clv_180d"] >= clv_threshold

        if high_risk and high_value:
            return "High Risk / High Value"
        if high_risk and not high_value:
            return "High Risk / Low Value"
        if not high_risk and high_value:
            return "Low Risk / High Value"
        return "Low Risk / Low Value"

    df = df.copy()
    df["value_risk_segment"] = df.apply(label_row, axis=1)
    return df, churn_threshold, clv_threshold



def save_basic_scatter(df: pd.DataFrame, output_dir: Path):
    plt.figure(figsize=(8, 6))
    plt.scatter(df["churn_probability"], df["predicted_clv_180d"], alpha=0.5)
    plt.xlabel("Churn Probability")
    plt.ylabel("Predicted CLV (next 180 days)")
    plt.title("Customer Risk vs Value")
    plt.tight_layout()
    plt.savefig(output_dir / "customer_risk_vs_value_scatter.png", dpi=150)
    plt.close()



def save_quadrant_scatter(df: pd.DataFrame, churn_threshold: float, clv_threshold: float, output_dir: Path):
    color_map = {
        "High Risk / High Value": "tab:red",
        "High Risk / Low Value": "tab:orange",
        "Low Risk / High Value": "tab:green",
        "Low Risk / Low Value": "tab:blue",
    }

    plt.figure(figsize=(10, 7))
    for segment, part in df.groupby("value_risk_segment"):
        plt.scatter(
            part["churn_probability"],
            part["predicted_clv_180d"],
            alpha=0.6,
            label=f"{segment} (n={len(part)})",
            color=color_map.get(segment),
        )

    plt.axvline(churn_threshold, linestyle="--", linewidth=1)
    plt.axhline(clv_threshold, linestyle="--", linewidth=1)
    plt.xlabel("Churn Probability")
    plt.ylabel("Predicted CLV (next 180 days)")
    plt.title("Customer Value vs Churn Risk Segments")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "customer_value_vs_churn_quadrants.png", dpi=150)
    plt.close()



def save_segment_summary(df: pd.DataFrame, output_dir: Path):
    summary = (
        df.groupby("value_risk_segment")
        .agg(
            customers=("value_risk_segment", "size"),
            avg_churn_probability=("churn_probability", "mean"),
            avg_predicted_clv_180d=("predicted_clv_180d", "mean"),
            median_predicted_clv_180d=("predicted_clv_180d", "median"),
            total_predicted_clv_180d=("predicted_clv_180d", "sum"),
        )
        .reset_index()
        .sort_values("total_predicted_clv_180d", ascending=False)
    )
    summary.to_csv(output_dir / "customer_value_risk_segment_summary.csv", index=False)
    return summary



def write_summary_text(df: pd.DataFrame, segment_summary: pd.DataFrame, churn_threshold: float, clv_threshold: float, output_dir: Path):
    top_segment = segment_summary.iloc[0]["value_risk_segment"] if not segment_summary.empty else "N/A"
    lines = [
        "CUSTOMER VALUE VS CHURN RISK VISUALIZATION SUMMARY",
        "=" * 56,
        f"Rows used: {len(df):,}",
        f"Median churn probability threshold: {churn_threshold:.4f}",
        f"Median predicted CLV threshold: {clv_threshold:,.2f}",
        f"Average churn probability: {df['churn_probability'].mean():.4f}",
        f"Average predicted CLV: {df['predicted_clv_180d'].mean():,.2f}",
        f"Top segment by total predicted CLV: {top_segment}",
        "",
        "Segment counts:",
    ]

    counts = df["value_risk_segment"].value_counts().to_dict()
    for key, value in counts.items():
        lines.append(f"- {key}: {value:,}")

    with open(output_dir / "value_risk_visualization_summary.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))



def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        df = build_input_dataframe(args)
    except Exception as exc:
        print(f"ERROR while loading input data: {exc}")
        sys.exit(1)

    df = df.copy()
    df["churn_probability"] = pd.to_numeric(df["churn_probability"], errors="coerce")
    df["predicted_clv_180d"] = pd.to_numeric(df["predicted_clv_180d"], errors="coerce")
    df = df.dropna(subset=["churn_probability", "predicted_clv_180d"])

    if df.empty:
        print("ERROR: No valid rows found after cleaning churn_probability and predicted_clv_180d.")
        sys.exit(1)

    df, churn_threshold, clv_threshold = assign_quadrants(df)
    df.to_csv(output_dir / "customer_value_risk_scored.csv", index=False)

    save_basic_scatter(df, output_dir)
    save_quadrant_scatter(df, churn_threshold, clv_threshold, output_dir)
    segment_summary = save_segment_summary(df, output_dir)
    write_summary_text(df, segment_summary, churn_threshold, clv_threshold, output_dir)

    print("Visualization completed successfully.")
    print(f"Rows used: {len(df):,}")
    print(f"Output directory: {output_dir}")
    print("Files created:")
    print("- customer_risk_vs_value_scatter.png")
    print("- customer_value_vs_churn_quadrants.png")
    print("- customer_value_risk_segment_summary.csv")
    print("- customer_value_risk_scored.csv")
    print("- value_risk_visualization_summary.txt")


if __name__ == "__main__":
    main()
