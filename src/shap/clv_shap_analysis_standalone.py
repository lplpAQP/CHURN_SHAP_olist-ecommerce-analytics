import argparse
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=UserWarning)

try:
    import shap
except ImportError as e:
    raise SystemExit(
        "ERROR: The 'shap' package is not installed.\n"
        "Install it with:\n"
        "pip install shap"
    ) from e


# ==========================================================
# CONFIG
# ==========================================================

MODEL_FEATURES = [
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

DEFAULT_ID_COL = "customer_unique_id"


# ==========================================================
# HELPERS
# ==========================================================

def validate_required_columns(df: pd.DataFrame, required_cols: list[str], label: str) -> None:
    missing = sorted(set(required_cols) - set(df.columns))
    if missing:
        raise SystemExit(
            f"ERROR: Missing required columns in {label}: {missing}\n"
            f"Available columns:\n{list(df.columns)}"
        )


def prepare_clv_features(df: pd.DataFrame, feature_names: list[str]) -> pd.DataFrame:
    """
    Rebuild the expected CLV model input matrix.
    Uses conservative filling logic so the matrix is complete and aligned.
    """
    x = df.copy()

    # Ensure all required base columns exist
    validate_required_columns(x, feature_names, "raw feature data")

    # Zero-fill some behavior counts
    zero_fill_cols = [
        "order_count",
        "orders_per_month",
        "product_diversity",
        "avg_installments",
    ]
    for col in zero_fill_cols:
        if col in x.columns:
            x[col] = x[col].fillna(0)

    # Median-fill time / experience columns
    median_fill_cols = [
        "recency_days",
        "avg_review_score",
        "avg_delivery_delay_days",
        "avg_days_between_orders",
        "order_interval_variability",
        "gap_ratio",
        "customer_lifetime_days",
    ]
    for col in median_fill_cols:
        if col in x.columns:
            x[col] = x[col].fillna(x[col].median())

    # Recompute engineered spend fields if missing
    if "avg_order_value" in x.columns:
        x["avg_order_value"] = x["avg_order_value"].fillna(0)
    if "spend_per_order" in x.columns:
        x["spend_per_order"] = x["spend_per_order"].fillna(x["avg_order_value"])
    if "spend_per_day" in x.columns:
        x["spend_per_day"] = x["spend_per_day"].fillna(0)

    # Final matrix in exact model order
    x = x[feature_names].copy()

    # Final safety fill
    for col in x.columns:
        if x[col].isnull().any():
            if pd.api.types.is_numeric_dtype(x[col]):
                x[col] = x[col].fillna(x[col].median())
            else:
                x[col] = x[col].fillna(0)

    remaining_nulls = x.isnull().sum()
    remaining_nulls = remaining_nulls[remaining_nulls > 0]
    if not remaining_nulls.empty:
        raise SystemExit(
            "ERROR: Null values remain after preprocessing:\n"
            f"{remaining_nulls.to_string()}"
        )

    return x


def safe_predict(model, x: pd.DataFrame) -> np.ndarray:
    if hasattr(model, "predict"):
        pred = model.predict(x)
        return np.asarray(pred)
    raise SystemExit("ERROR: Loaded model does not support predict().")


def make_summary_bar_plot(shap_values: np.ndarray, x: pd.DataFrame, outpath: Path) -> None:
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    order = np.argsort(mean_abs_shap)[::-1]

    plot_df = pd.DataFrame({
        "feature": x.columns[order],
        "mean_abs_shap": mean_abs_shap[order]
    }).head(20)

    plt.figure(figsize=(10, 7))
    plt.barh(plot_df["feature"][::-1], plot_df["mean_abs_shap"][::-1])
    plt.xlabel("Mean |SHAP value|")
    plt.ylabel("Feature")
    plt.title("CLV SHAP Summary Bar Plot")
    plt.tight_layout()
    plt.savefig(outpath, dpi=300, bbox_inches="tight")
    plt.close()


def make_beeswarm_plot(shap_values, x: pd.DataFrame, outpath: Path) -> None:
    plt.figure()
    shap.summary_plot(shap_values, x, show=False)
    plt.tight_layout()
    plt.savefig(outpath, dpi=300, bbox_inches="tight")
    plt.close()


def make_dependence_plots(shap_values, x: pd.DataFrame, top_features: list[str], output_dir: Path) -> None:
    for feature in top_features:
        plt.figure()
        shap.dependence_plot(feature, shap_values, x, show=False)
        plt.tight_layout()
        plt.savefig(output_dir / f"clv_shap_dependence_{feature}.png", dpi=300, bbox_inches="tight")
        plt.close()


def make_waterfall_plots(
    shap_explanation,
    scored_df: pd.DataFrame,
    id_col: str,
    output_dir: Path,
    n_customers: int = 5,
) -> None:
    top_positions = scored_df["predicted_clv_180d"].nlargest(n_customers).index.tolist()

    for rank, pos in enumerate(top_positions, start=1):
        customer_id = str(scored_df.loc[pos, id_col]) if id_col in scored_df.columns else f"row_{pos}"
        safe_customer_id = "".join(c for c in customer_id if c.isalnum())[:32] or f"row_{pos}"

        plt.figure()
        shap.plots.waterfall(shap_explanation[pos], show=False)
        plt.tight_layout()
        plt.savefig(
            output_dir / f"clv_shap_waterfall_top_value_{rank}_{safe_customer_id}.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()


def create_directional_effects(shap_values: np.ndarray, x: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for i, col in enumerate(x.columns):
        feature_vals = x[col].values
        shap_col = shap_values[:, i]

        q25 = np.nanpercentile(feature_vals, 25)
        q75 = np.nanpercentile(feature_vals, 75)

        low_mask = feature_vals <= q25
        high_mask = feature_vals >= q75

        low_mean_shap = float(np.nanmean(shap_col[low_mask])) if low_mask.any() else np.nan
        high_mean_shap = float(np.nanmean(shap_col[high_mask])) if high_mask.any() else np.nan

        if np.isnan(low_mean_shap) or np.isnan(high_mean_shap):
            tendency = "undetermined"
        elif high_mean_shap > low_mean_shap:
            tendency = "higher values increase predicted CLV"
        elif high_mean_shap < low_mean_shap:
            tendency = "higher values reduce predicted CLV"
        else:
            tendency = "neutral"

        rows.append({
            "feature": col,
            "mean_abs_shap": float(np.mean(np.abs(shap_col))),
            "mean_shap": float(np.mean(shap_col)),
            "low_value_mean_shap": low_mean_shap,
            "high_value_mean_shap": high_mean_shap,
            "directional_tendency": tendency,
        })

    return pd.DataFrame(rows).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


def create_feature_importance(shap_values: np.ndarray, x: pd.DataFrame) -> pd.DataFrame:
    return (
        pd.DataFrame({
            "feature": x.columns,
            "mean_abs_shap": np.abs(shap_values).mean(axis=0),
            "mean_shap": shap_values.mean(axis=0),
        })
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )


def create_top_value_customer_contributions(
    shap_values: np.ndarray,
    x: pd.DataFrame,
    scored_df: pd.DataFrame,
    id_col: str,
    top_n_customers: int = 500,
) -> pd.DataFrame:
    top_positions = scored_df["predicted_clv_180d"].nlargest(top_n_customers).index.tolist()

    rows = []
    for pos in top_positions:
        customer_id = scored_df.loc[pos, id_col] if id_col in scored_df.columns else pos
        pred_clv = scored_df.loc[pos, "predicted_clv_180d"]

        for j, feature in enumerate(x.columns):
            rows.append({
                id_col: customer_id,
                "row_index": int(pos),
                "predicted_clv_180d": pred_clv,
                "feature": feature,
                "feature_value": x.loc[pos, feature],
                "shap_value": shap_values[pos, j],
                "abs_shap_value": abs(shap_values[pos, j]),
            })

    return (
        pd.DataFrame(rows)
        .sort_values([id_col, "abs_shap_value"], ascending=[True, False])
        .reset_index(drop=True)
    )


def create_top20_customer_driver_summary(
    shap_values: np.ndarray,
    x: pd.DataFrame,
    scored_df: pd.DataFrame,
    id_col: str,
    top_n_customers: int = 20,
    top_k_features: int = 10,
) -> pd.DataFrame:
    top_positions = scored_df["predicted_clv_180d"].nlargest(top_n_customers).index.tolist()

    rows = []
    for pos in top_positions:
        customer_id = scored_df.loc[pos, id_col] if id_col in scored_df.columns else pos
        pred_clv = scored_df.loc[pos, "predicted_clv_180d"]

        contribs = pd.DataFrame({
            "feature": x.columns,
            "feature_value": x.loc[pos].values,
            "shap_value": shap_values[pos, :],
        })
        contribs["abs_shap_value"] = contribs["shap_value"].abs()
        contribs = contribs.sort_values("abs_shap_value", ascending=False).head(top_k_features)

        for _, row in contribs.iterrows():
            rows.append({
                id_col: customer_id,
                "row_index": int(pos),
                "predicted_clv_180d": pred_clv,
                "feature": row["feature"],
                "feature_value": row["feature_value"],
                "shap_value": row["shap_value"],
                "abs_shap_value": row["abs_shap_value"],
                "effect_direction": "increases predicted CLV" if row["shap_value"] > 0 else "reduces predicted CLV",
            })

    return pd.DataFrame(rows).reset_index(drop=True)


def write_readme(output_dir: Path, feature_importance: pd.DataFrame) -> None:
    top_features = feature_importance.head(10)["feature"].tolist()
    readme_text = f"""CLV SHAP ANALYSIS OUTPUTS

Files included:
- clv_shap_feature_importance.csv
- clv_shap_directional_effects.csv
- clv_shap_top500_high_value_customers.csv
- clv_shap_top20_customer_driver_summary.csv
- clv_shap_summary_beeswarm.png
- clv_shap_summary_bar.png
- dependence plots for top drivers
- waterfall plots for top-value customers

Top global CLV drivers from this run:
{chr(10).join(f"- {f}" for f in top_features)}

Notes:
- SHAP was computed on the trained CLV XGBoost model
- Positive SHAP values push predictions toward higher CLV
- Negative SHAP values push predictions toward lower CLV
"""
    (output_dir / "README.txt").write_text(readme_text, encoding="utf-8")


# ==========================================================
# MAIN
# ==========================================================

def main():
    parser = argparse.ArgumentParser(description="Standalone SHAP analysis for CLV XGBoost model.")
    parser.add_argument("--features-file", required=True, help="Path to customer_features_ml.csv")
    parser.add_argument("--model-file", required=True, help="Path to clv_xgboost_model.joblib")
    parser.add_argument("--output-dir", required=True, help="Folder where SHAP outputs will be saved")
    parser.add_argument("--id-col", default=DEFAULT_ID_COL, help="Customer ID column name")
    parser.add_argument("--sample-size", type=int, default=15000, help="Optional SHAP sample size for speed. Use 0 for full data.")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("CLV SHAP ANALYSIS - STANDALONE")
    print("=" * 80)

    print("\n[1/7] Loading CLV model...")
    model = joblib.load(args.model_file)
    print(f"Loaded model type: {type(model)}")

    print("\n[2/7] Loading feature data...")
    df = pd.read_csv(args.features_file)
    print(f"Feature data shape: {df.shape}")

    validate_required_columns(df, MODEL_FEATURES + [args.id_col], "feature data")

    print("\n[3/7] Preparing model matrix...")
    x = prepare_clv_features(df, MODEL_FEATURES)
    print(f"Prepared model matrix shape: {x.shape}")

    print("\n[4/7] Scoring CLV predictions...")
    pred = safe_predict(model, x)

    scored_df = df.copy()
    scored_df["predicted_clv_180d"] = pred

    print("\n[5/7] Computing SHAP values...")
    use_sampling = args.sample_size is not None and args.sample_size > 0 and len(x) > args.sample_size

    if use_sampling:
        sampled_idx = x.sample(args.sample_size, random_state=42).sort_index().index
        x_for_shap = x.loc[sampled_idx].copy().reset_index(drop=True)
        scored_for_shap = scored_df.loc[sampled_idx].copy().reset_index(drop=True)
        print(f"Using SHAP sample of {len(x_for_shap):,} rows for plots/summary.")
    else:
        x_for_shap = x.copy().reset_index(drop=True)
        scored_for_shap = scored_df.copy().reset_index(drop=True)
        print(f"Using full dataset of {len(x_for_shap):,} rows for SHAP.")

    explainer = shap.TreeExplainer(model)
    shap_explanation = explainer(x_for_shap)
    shap_values = shap_explanation.values

    if len(shap_values.shape) == 3:
        shap_values = shap_values[:, :, 0]

    print("\n[6/7] Writing CSV outputs...")
    feature_importance = create_feature_importance(shap_values, x_for_shap)
    directional_effects = create_directional_effects(shap_values, x_for_shap)

    feature_importance.to_csv(output_dir / "clv_shap_feature_importance.csv", index=False)
    directional_effects.to_csv(output_dir / "clv_shap_directional_effects.csv", index=False)

    scored_for_customers = scored_for_shap.copy()
    x_for_customers = x_for_shap.copy()
    shap_values_for_customers = shap_values

    top500 = create_top_value_customer_contributions(
        shap_values_for_customers, x_for_customers, scored_for_customers, args.id_col, top_n_customers=500
    )
    top20 = create_top20_customer_driver_summary(
        shap_values_for_customers, x_for_customers, scored_for_customers, args.id_col, top_n_customers=20, top_k_features=10
    )

    top500.to_csv(output_dir / "clv_shap_top500_high_value_customers.csv", index=False)
    top20.to_csv(output_dir / "clv_shap_top20_customer_driver_summary.csv", index=False)

    write_readme(output_dir, feature_importance)

    print("\n[7/7] Writing SHAP plots...")
    make_beeswarm_plot(shap_values, x_for_shap, output_dir / "clv_shap_summary_beeswarm.png")
    make_summary_bar_plot(shap_values, x_for_shap, output_dir / "clv_shap_summary_bar.png")

    top_features = feature_importance.head(5)["feature"].tolist()
    make_dependence_plots(shap_values, x_for_shap, top_features, output_dir)
    make_waterfall_plots(shap_explanation, scored_for_customers, args.id_col, output_dir, n_customers=5)

    print("\nDone.")
    print(f"Outputs saved to: {output_dir}")


if __name__ == "__main__":
    main()