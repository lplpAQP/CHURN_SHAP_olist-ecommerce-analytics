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
# CONFIG / FEATURE LOGIC
# ==========================================================

BASE_FEATURES = [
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

MISSING_FLAG_FEATURES = [
    "avg_review_score_missing",
    "avg_delivery_delay_days_missing",
]

DEFAULT_ID_COL = "customer_unique_id"
DEFAULT_TARGET_COL = "churn_flag"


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


def prepare_features(df: pd.DataFrame, feature_names: list[str]) -> pd.DataFrame:
    """
    Rebuild the same feature-prep logic used in the churn training script.
    """
    x = df.copy()

    # Create missing flags for selected columns
    for col in ["avg_review_score", "avg_delivery_delay_days"]:
        if col not in x.columns:
            raise SystemExit(f"ERROR: Required column '{col}' not found in input data.")
        flag_col = f"{col}_missing"
        x[flag_col] = x[col].isnull().astype(int)

    # Zero-fill columns
    zero_fill_cols = [
        "order_count",
        "orders_per_month",
        "total_spent",
        "product_diversity",
        "avg_installments",
    ]
    for col in zero_fill_cols:
        if col not in x.columns:
            raise SystemExit(f"ERROR: Required column '{col}' not found in input data.")
        x[col] = x[col].fillna(0)

    # Median-fill columns
    median_fill_cols = [
        "recency_days",
        "customer_lifetime_days",
    ]
    for col in median_fill_cols:
        if col not in x.columns:
            raise SystemExit(f"ERROR: Required column '{col}' not found in input data.")
        median_value = x[col].median()
        x[col] = x[col].fillna(median_value)

    # Recompute engineered spend features if missing
    for col in ["avg_order_value", "spend_per_order", "spend_per_day"]:
        if col not in x.columns:
            raise SystemExit(f"ERROR: Required column '{col}' not found in input data.")

    mask = x["avg_order_value"].isnull()
    x.loc[mask, "avg_order_value"] = np.where(
        x.loc[mask, "order_count"] > 0,
        x.loc[mask, "total_spent"] / x.loc[mask, "order_count"],
        0,
    )

    mask = x["spend_per_order"].isnull()
    x.loc[mask, "spend_per_order"] = np.where(
        x.loc[mask, "order_count"] > 0,
        x.loc[mask, "total_spent"] / x.loc[mask, "order_count"],
        0,
    )

    mask = x["spend_per_day"].isnull()
    x.loc[mask, "spend_per_day"] = np.where(
        x.loc[mask, "customer_lifetime_days"] > 0,
        x.loc[mask, "total_spent"] / x.loc[mask, "customer_lifetime_days"],
        0,
    )

    # Interval features
    interval_cols = [
        "avg_days_between_orders",
        "min_days_between_orders",
        "max_days_between_orders",
        "order_interval_variability",
        "gap_acceleration",
        "gap_ratio",
    ]
    for col in interval_cols:
        if col not in x.columns:
            raise SystemExit(f"ERROR: Required column '{col}' not found in input data.")

        single_order_mask = x["order_count"] <= 1
        x.loc[single_order_mask & x[col].isnull(), col] = 0

        median_value = x.loc[x[col].notnull(), col].median()
        x[col] = x[col].fillna(median_value)

    # Experience features
    experience_cols = [
        "avg_review_score",
        "avg_delivery_delay_days",
    ]
    for col in experience_cols:
        median_value = x[col].median()
        x[col] = x[col].fillna(median_value)

    # Final model matrix in exact feature order
    validate_required_columns(x, feature_names, "prepared feature matrix")
    x = x[feature_names].copy()

    # Safety check
    remaining_nulls = x.isnull().sum()
    remaining_nulls = remaining_nulls[remaining_nulls > 0]
    if not remaining_nulls.empty:
        raise SystemExit(
            "ERROR: Null values remain after preprocessing:\n"
            f"{remaining_nulls.to_string()}"
        )

    return x


def safe_predict_proba(model, x: pd.DataFrame) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(x)[:, 1]
    raise SystemExit("ERROR: Loaded model does not support predict_proba().")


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
    plt.title("Churn SHAP Summary Bar Plot")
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
        plt.savefig(output_dir / f"churn_shap_dependence_{feature}.png", dpi=300, bbox_inches="tight")
        plt.close()


def make_waterfall_plots(
    shap_explanation,
    scored_df: pd.DataFrame,
    id_col: str,
    output_dir: Path,
    n_customers: int = 5,
) -> None:
    top_positions = scored_df["churn_probability"].nlargest(n_customers).index.tolist()

    for rank, pos in enumerate(top_positions, start=1):
        customer_id = str(scored_df.loc[pos, id_col]) if id_col in scored_df.columns else f"row_{pos}"
        safe_customer_id = "".join(c for c in customer_id if c.isalnum())[:32] or f"row_{pos}"

        plt.figure()
        shap.plots.waterfall(shap_explanation[pos], show=False)
        plt.tight_layout()
        plt.savefig(
            output_dir / f"churn_shap_waterfall_top_risk_{rank}_{safe_customer_id}.png",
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
            tendency = "higher values increase churn risk"
        elif high_mean_shap < low_mean_shap:
            tendency = "higher values reduce churn risk"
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


def create_top_risk_customer_contributions(
    shap_values: np.ndarray,
    x: pd.DataFrame,
    scored_df: pd.DataFrame,
    id_col: str,
    top_n_customers: int = 500,
) -> pd.DataFrame:
    top_positions = scored_df["churn_probability"].nlargest(top_n_customers).index.tolist()

    rows = []
    for pos in top_positions:
        customer_id = scored_df.loc[pos, id_col] if id_col in scored_df.columns else pos
        churn_prob = scored_df.loc[pos, "churn_probability"]

        for j, feature in enumerate(x.columns):
            rows.append({
                id_col: customer_id,
                "row_index": int(pos),
                "churn_probability": churn_prob,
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
    top_positions = scored_df["churn_probability"].nlargest(top_n_customers).index.tolist()

    rows = []
    for pos in top_positions:
        customer_id = scored_df.loc[pos, id_col] if id_col in scored_df.columns else pos
        churn_prob = scored_df.loc[pos, "churn_probability"]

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
                "churn_probability": churn_prob,
                "feature": row["feature"],
                "feature_value": row["feature_value"],
                "shap_value": row["shap_value"],
                "abs_shap_value": row["abs_shap_value"],
                "effect_direction": "increases churn risk" if row["shap_value"] > 0 else "reduces churn risk",
            })

    return pd.DataFrame(rows).reset_index(drop=True)


def write_readme(output_dir: Path, feature_importance: pd.DataFrame) -> None:
    top_features = feature_importance.head(10)["feature"].tolist()
    readme_text = f"""CHURN SHAP ANALYSIS OUTPUTS

Files included:
- churn_shap_feature_importance.csv
- churn_shap_directional_effects.csv
- churn_shap_top500_high_risk_customers.csv
- churn_shap_top20_customer_driver_summary.csv
- churn_shap_summary_beeswarm.png
- churn_shap_summary_bar.png
- dependence plots for top drivers
- waterfall plots for top-risk customers

Top global churn drivers from this run:
{chr(10).join(f"- {f}" for f in top_features)}

Notes:
- SHAP was computed on the trained XGBoost model from xgb_churn_model_bundle.joblib
- Feature preparation reproduced the churn training logic before explanation
- Positive SHAP values push predictions toward higher churn risk
- Negative SHAP values push predictions toward lower churn risk
"""
    (output_dir / "README.txt").write_text(readme_text, encoding="utf-8")


# ==========================================================
# MAIN
# ==========================================================

def main():
    parser = argparse.ArgumentParser(description="Standalone SHAP analysis for churn XGBoost model.")
    parser.add_argument("--features-file", required=True, help="Path to customer_features_ml.csv")
    parser.add_argument("--bundle-file", required=True, help="Path to xgb_churn_model_bundle.joblib")
    parser.add_argument("--scored-file", default=None, help="Optional path to customer_churn_scored_full.csv")
    parser.add_argument("--output-dir", required=True, help="Folder where SHAP outputs will be saved")
    parser.add_argument("--id-col", default=DEFAULT_ID_COL, help="Customer ID column name")
    parser.add_argument("--target-col", default=DEFAULT_TARGET_COL, help="Target column name")
    parser.add_argument("--sample-size", type=int, default=15000, help="Optional SHAP sample size for speed. Use 0 for full data.")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("CHURN SHAP ANALYSIS - STANDALONE")
    print("=" * 80)

    # Load bundle
    print("\n[1/7] Loading model bundle...")
    bundle = joblib.load(args.bundle_file)

    if not isinstance(bundle, dict):
        raise SystemExit("ERROR: Model bundle is not a dictionary.")

    required_bundle_keys = {"model", "feature_names"}
    missing_bundle_keys = required_bundle_keys - set(bundle.keys())
    if missing_bundle_keys:
        raise SystemExit(f"ERROR: Bundle missing keys: {sorted(missing_bundle_keys)}")

    model = bundle["model"]
    feature_names = list(bundle["feature_names"])
    best_threshold = bundle.get("best_threshold", None)

    print(f"Loaded bundle keys: {list(bundle.keys())}")
    print(f"Feature count from bundle: {len(feature_names)}")
    if best_threshold is not None:
        print(f"Best threshold in bundle: {best_threshold}")

    # Load features
    print("\n[2/7] Loading feature data...")
    df = pd.read_csv(args.features_file)
    print(f"Feature data shape: {df.shape}")

    validate_required_columns(df, BASE_FEATURES + [args.id_col], "feature data")

    # Prepare X
    print("\n[3/7] Rebuilding model input matrix...")
    x = prepare_features(df, feature_names)
    print(f"Prepared model matrix shape: {x.shape}")

    # Score model
    print("\n[4/7] Scoring customers with the loaded XGBoost model...")
    pred = safe_predict_proba(model, x)

    scored_df = df.copy()
    scored_df["churn_probability"] = pred

    if args.scored_file:
        try:
            original_scored = pd.read_csv(args.scored_file)
            if "churn_probability" in original_scored.columns and args.id_col in original_scored.columns:
                merged = scored_df[[args.id_col, "churn_probability"]].merge(
                    original_scored[[args.id_col, "churn_probability"]],
                    on=args.id_col,
                    suffixes=("_recomputed", "_original"),
                    how="inner",
                )
                if not merged.empty:
                    corr = merged["churn_probability_recomputed"].corr(merged["churn_probability_original"])
                    mae = np.mean(np.abs(
                        merged["churn_probability_recomputed"] - merged["churn_probability_original"]
                    ))
                    print(f"Prediction alignment vs scored file -> correlation: {corr:.6f}, MAE: {mae:.12f}")
        except Exception as e:
            print(f"Warning: Could not validate against scored file. Reason: {e}")

    # SHAP sample for speed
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

    # Save CSVs
    print("\n[6/7] Writing CSV outputs...")
    feature_importance = create_feature_importance(shap_values, x_for_shap)
    directional_effects = create_directional_effects(shap_values, x_for_shap)

    feature_importance.to_csv(output_dir / "churn_shap_feature_importance.csv", index=False)
    directional_effects.to_csv(output_dir / "churn_shap_directional_effects.csv", index=False)

    scored_for_customers = scored_for_shap.copy()
    x_for_customers = x_for_shap.copy()
    shap_values_for_customers = shap_values

    top500 = create_top_risk_customer_contributions(
        shap_values_for_customers, x_for_customers, scored_for_customers, args.id_col, top_n_customers=500
    )
    top20 = create_top20_customer_driver_summary(
        shap_values_for_customers, x_for_customers, scored_for_customers, args.id_col, top_n_customers=20, top_k_features=10
    )

    top500.to_csv(output_dir / "churn_shap_top500_high_risk_customers.csv", index=False)
    top20.to_csv(output_dir / "churn_shap_top20_customer_driver_summary.csv", index=False)

    # Plots
    print("\n[7/7] Writing SHAP plots...")
    make_beeswarm_plot(shap_values, x_for_shap, output_dir / "churn_shap_summary_beeswarm.png")
    make_summary_bar_plot(shap_values, x_for_shap, output_dir / "churn_shap_summary_bar.png")

    top_features = feature_importance.head(5)["feature"].tolist()
    make_dependence_plots(shap_values, x_for_shap, top_features, output_dir)
    make_waterfall_plots(shap_explanation, scored_for_customers, args.id_col, output_dir, n_customers=5)

    write_readme(output_dir, feature_importance)

    print("\nDone.")
    print(f"Outputs saved to: {output_dir}")


if __name__ == "__main__":
    main()