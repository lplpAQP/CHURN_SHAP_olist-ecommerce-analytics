# ==========================================================
# CHURN PREDICTION MODEL
# Using customer_features_ml
# Production-ready version:
# - Train / Validation / Test split
# - Safer required-column validation
# - Feature-specific imputation
# - Threshold tuning on validation only
# - Final evaluation on test only
# - Logistic Regression, Random Forest, XGBoost
# - ROC-AUC, PR-AUC, Precision, Recall, F1
# - Confusion Matrix
# - Feature importance
# - ROC and Precision-Recall curves
# - Automatic saving of CSV outputs and PNG charts
# - Timestamped output folder for each run
# - Runtime tracking by section
# ==========================================================

import pandas as pd
import numpy as np
import time

from pathlib import Path
from datetime import datetime
from sqlalchemy import create_engine

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    precision_recall_curve
)

import xgboost as xgb
import matplotlib.pyplot as plt
import joblib


# ----------------------------------------------------------
# 0) OUTPUT FOLDER
# ----------------------------------------------------------

BASE_OUTPUT_DIR = Path(r"C:\Users\<your_path>")
run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_DIR = BASE_OUTPUT_DIR / f"run_{run_timestamp}"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print(f"Run output folder: {OUTPUT_DIR}")


# ----------------------------------------------------------
# 0B) RUNTIME TRACKING
# ----------------------------------------------------------

script_start_time = time.time()
section_start_time = time.time()

def log_section_time(section_name):
    global section_start_time
    now = time.time()
    elapsed = now - section_start_time
    print(f"\n[Runtime] {section_name}: {elapsed:.2f} seconds")
    section_start_time = now


# ----------------------------------------------------------
# 1) LOAD DATA FROM POSTGRESQL
# ----------------------------------------------------------

DB_USER = ""
DB_PASS = ""
DB_HOST = ""
DB_PORT = ""
DB_NAME = ""

engine = create_engine(
    f"postgresql://{DB_USER}:{DB_PASS}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
)

TABLE_NAME = "customer_features_ml"
query = f"SELECT * FROM {TABLE_NAME}"
df = pd.read_sql(query, engine)

print("Dataset shape:", df.shape)
log_section_time("Data load from PostgreSQL")


# ----------------------------------------------------------
# 2) DEFINE TARGET AND FEATURES
# ----------------------------------------------------------

target = "churn_flag"

base_features = [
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
    "customer_lifetime_days"
]


# ----------------------------------------------------------
# 3) VALIDATE REQUIRED COLUMNS BEFORE TRAINING
# ----------------------------------------------------------

required_columns = [target] + base_features
available_columns = df.columns.tolist()

missing_columns = sorted(set(required_columns) - set(available_columns))

print("\n" + "=" * 80)
print("COLUMN VALIDATION")
print("=" * 80)
print(f"Required column count : {len(required_columns)}")
print(f"Available column count: {len(available_columns)}")

if missing_columns:
    print(f"\nERROR: Missing required columns in table '{TABLE_NAME}':")
    for col in missing_columns:
        print(f" - {col}")

    print("\nAvailable columns found in the table:")
    for col in available_columns:
        print(f" - {col}")

    raise SystemExit(
        "\nTraining aborted. Add the missing columns to the training table before rerunning."
    )

print("\nAll required columns are present. Proceeding with training...")


# ----------------------------------------------------------
# 4) BUILD X, y, AND CUSTOMER ID
# ----------------------------------------------------------

id_col = "customer_unique_id"

if id_col not in df.columns:
    raise SystemExit(f"Required ID column '{id_col}' not found in table '{TABLE_NAME}'.")

customer_ids = df[id_col].copy()
X = df[base_features].copy()
y = df[target].copy()


# ----------------------------------------------------------
# 5) FEATURE-SPECIFIC IMPUTATION
# ----------------------------------------------------------

print("\n" + "=" * 80)
print("FEATURE-SPECIFIC IMPUTATION")
print("=" * 80)

null_counts_before = X.isnull().sum()
null_counts_before = null_counts_before[null_counts_before > 0].sort_values(ascending=False)

if not null_counts_before.empty:
    print("Null counts before imputation:")
    print(null_counts_before)
else:
    print("No null values found before imputation.")


# -----------------------------
# A) Missing flags for selected experience features
# -----------------------------

for col in ["avg_review_score", "avg_delivery_delay_days"]:
    flag_col = f"{col}_missing"
    X[flag_col] = X[col].isnull().astype(int)

missing_flag_features = [
    "avg_review_score_missing",
    "avg_delivery_delay_days_missing"
]


# -----------------------------
# B) Fill simple count / amount features with 0
# -----------------------------

zero_fill_cols = [
    "order_count",
    "orders_per_month",
    "total_spent",
    "product_diversity",
    "avg_installments"
]

for col in zero_fill_cols:
    X[col] = X[col].fillna(0)


# -----------------------------
# C) Core behavioral duration features:
# median, not zero
# -----------------------------

median_fill_cols = [
    "recency_days",
    "customer_lifetime_days"
]

for col in median_fill_cols:
    median_value = X[col].median()
    X[col] = X[col].fillna(median_value)


# -----------------------------
# D) Recompute engineered spend features if possible
# -----------------------------

mask = X["avg_order_value"].isnull()
X.loc[mask, "avg_order_value"] = np.where(
    X.loc[mask, "order_count"] > 0,
    X.loc[mask, "total_spent"] / X.loc[mask, "order_count"],
    0
)

mask = X["spend_per_order"].isnull()
X.loc[mask, "spend_per_order"] = np.where(
    X.loc[mask, "order_count"] > 0,
    X.loc[mask, "total_spent"] / X.loc[mask, "order_count"],
    0
)

mask = X["spend_per_day"].isnull()
X.loc[mask, "spend_per_day"] = np.where(
    X.loc[mask, "customer_lifetime_days"] > 0,
    X.loc[mask, "total_spent"] / X.loc[mask, "customer_lifetime_days"],
    0
)


# -----------------------------
# E) Interval features
# -----------------------------

interval_cols = [
    "avg_days_between_orders",
    "min_days_between_orders",
    "max_days_between_orders",
    "order_interval_variability",
    "gap_acceleration",
    "gap_ratio"
]

for col in interval_cols:
    single_order_mask = X["order_count"] <= 1
    X.loc[single_order_mask & X[col].isnull(), col] = 0

    median_value = X.loc[X[col].notnull(), col].median()
    X[col] = X[col].fillna(median_value)


# -----------------------------
# F) Experience features
# -----------------------------

experience_cols = [
    "avg_review_score",
    "avg_delivery_delay_days"
]

for col in experience_cols:
    median_value = X[col].median()
    X[col] = X[col].fillna(median_value)


# -----------------------------
# G) Final safety check
# -----------------------------

null_counts_after = X.isnull().sum()
null_counts_after = null_counts_after[null_counts_after > 0].sort_values(ascending=False)

print("\nNull counts after imputation:")
if not null_counts_after.empty:
    print(null_counts_after)
    raise SystemExit(
        "\nTraining aborted. Some feature columns still contain nulls after imputation."
    )
else:
    print("No null values remain after feature-specific imputation.")


# -----------------------------
# H) Final feature list for modeling
# -----------------------------

features_for_model = base_features + missing_flag_features

print("\nFinal feature list used for modeling:")
for col in features_for_model:
    print(f" - {col}")

X = X[features_for_model].copy()

log_section_time("Column validation and feature-specific imputation")


# ----------------------------------------------------------
# 6) TRAIN / VALIDATION / TEST SPLIT
# ----------------------------------------------------------

X_train, X_temp, y_train, y_temp, id_train, id_temp = train_test_split(
    X, y, customer_ids,
    test_size=0.40,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test, id_val, id_test = train_test_split(
    X_temp, y_temp, id_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print("\n" + "=" * 80)
print("DATA SPLITS")
print("=" * 80)
print("Train shape      :", X_train.shape)
print("Validation shape :", X_val.shape)
print("Test shape       :", X_test.shape)


# ----------------------------------------------------------
# 7) SCALE FEATURES FOR LOGISTIC REGRESSION ONLY
# ----------------------------------------------------------

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

log_section_time("Data split and scaling")


# ----------------------------------------------------------
# 8) HELPER FUNCTIONS
# ----------------------------------------------------------

def evaluate_model(model_name, y_true, y_pred_prob, threshold=0.50):
    y_pred_class = (y_pred_prob >= threshold).astype(int)

    auc = roc_auc_score(y_true, y_pred_prob)
    pr_auc = average_precision_score(y_true, y_pred_prob)
    cm = confusion_matrix(y_true, y_pred_class)
    precision = precision_score(y_true, y_pred_class, zero_division=0)
    recall = recall_score(y_true, y_pred_class, zero_division=0)
    f1 = f1_score(y_true, y_pred_class, zero_division=0)

    print("\n" + "=" * 80)
    print(f"{model_name}")
    print("=" * 80)
    print(f"Threshold : {threshold:.2f}")
    print(f"ROC-AUC   : {auc:.4f}")
    print(f"PR-AUC    : {pr_auc:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1 Score  : {f1:.4f}")
    print("Confusion Matrix:")
    print(cm)

    return {
        "Model": model_name,
        "AUC": auc,
        "PR_AUC": pr_auc,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "Threshold": threshold,
        "TN": cm[0, 0],
        "FP": cm[0, 1],
        "FN": cm[1, 0],
        "TP": cm[1, 1]
    }, y_pred_class


def tune_threshold_by_f1(model_name, y_true, y_pred_prob, thresholds=None):
    if thresholds is None:
        thresholds = np.arange(0.05, 0.96, 0.01)

    rows = []

    for threshold in thresholds:
        y_pred_class = (y_pred_prob >= threshold).astype(int)

        precision = precision_score(y_true, y_pred_class, zero_division=0)
        recall = recall_score(y_true, y_pred_class, zero_division=0)
        f1 = f1_score(y_true, y_pred_class, zero_division=0)

        rows.append({
            "Model": model_name,
            "Threshold": round(float(threshold), 2),
            "Precision": precision,
            "Recall": recall,
            "F1": f1
        })

    threshold_df = pd.DataFrame(rows)

    best_row = threshold_df.sort_values(
        ["F1", "Recall", "Precision"],
        ascending=[False, False, False]
    ).iloc[0]

    best_threshold = float(best_row["Threshold"])

    print("\n" + "=" * 80)
    print(f"BEST VALIDATION THRESHOLD BY F1 - {model_name}")
    print("=" * 80)
    print(best_row)

    return best_threshold, threshold_df


def plot_threshold_curve(threshold_df, model_name):
    plt.figure(figsize=(8, 5))
    plt.plot(threshold_df["Threshold"], threshold_df["Precision"], label="Precision")
    plt.plot(threshold_df["Threshold"], threshold_df["Recall"], label="Recall")
    plt.plot(threshold_df["Threshold"], threshold_df["F1"], label="F1")
    plt.title(f"Threshold Tuning on Validation Set - {model_name}")
    plt.xlabel("Threshold")
    plt.ylabel("Score")
    plt.ylim(0, 1)
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / f"threshold_tuning_{model_name.lower().replace(' ', '_')}.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.show()
    plt.close()


def build_feature_importance_df(model_name, model, feature_names):
    if hasattr(model, "feature_importances_"):
        importance_values = model.feature_importances_
    elif hasattr(model, "coef_"):
        importance_values = np.abs(model.coef_[0])
    else:
        return None

    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": importance_values,
        "model": model_name
    }).sort_values("importance", ascending=False)

    return importance_df


# ----------------------------------------------------------
# 9) MODEL 1 - LOGISTIC REGRESSION
# ----------------------------------------------------------

log_model = LogisticRegression(max_iter=1000, random_state=42)
log_model.fit(X_train_scaled, y_train)

log_val_pred_prob = log_model.predict_proba(X_val_scaled)[:, 1]
log_test_pred_prob = log_model.predict_proba(X_test_scaled)[:, 1]

log_best_threshold, log_threshold_df = tune_threshold_by_f1(
    "Logistic Regression",
    y_val,
    log_val_pred_prob
)

log_results_test, log_test_pred_class = evaluate_model(
    "Logistic Regression (Final Test)",
    y_test,
    log_test_pred_prob,
    threshold=log_best_threshold
)

log_section_time("Logistic Regression training, tuning, and evaluation")


# ----------------------------------------------------------
# 10) MODEL 2 - RANDOM FOREST
# ----------------------------------------------------------

rf_model = RandomForestClassifier(
    n_estimators=300,
    max_depth=10,
    random_state=42
)
rf_model.fit(X_train, y_train)

rf_val_pred_prob = rf_model.predict_proba(X_val)[:, 1]
rf_test_pred_prob = rf_model.predict_proba(X_test)[:, 1]

rf_best_threshold, rf_threshold_df = tune_threshold_by_f1(
    "Random Forest",
    y_val,
    rf_val_pred_prob
)

rf_results_test, rf_test_pred_class = evaluate_model(
    "Random Forest (Final Test)",
    y_test,
    rf_test_pred_prob,
    threshold=rf_best_threshold
)

log_section_time("Random Forest training, tuning, and evaluation")


# ----------------------------------------------------------
# 11) MODEL 3 - XGBOOST
# ----------------------------------------------------------

xgb_model = xgb.XGBClassifier(
    n_estimators=400,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="logloss",
    random_state=42
)
xgb_model.fit(X_train, y_train)

# Save trained XGBoost model immediately after fitting
xgb_model_path = OUTPUT_DIR / "xgb_churn_model.joblib"
joblib.dump(xgb_model, xgb_model_path)
print(f"\nSaved XGBoost model to: {xgb_model_path}")

xgb_val_pred_prob = xgb_model.predict_proba(X_val)[:, 1]
xgb_test_pred_prob = xgb_model.predict_proba(X_test)[:, 1]

xgb_best_threshold, xgb_threshold_df = tune_threshold_by_f1(
    "XGBoost",
    y_val,
    xgb_val_pred_prob
)

xgb_results_test, xgb_test_pred_class = evaluate_model(
    "XGBoost (Final Test)",
    y_test,
    xgb_test_pred_prob,
    threshold=xgb_best_threshold
)

log_section_time("XGBoost training, tuning, and evaluation")


# ----------------------------------------------------------
# 12) FINAL MODEL COMPARISON ON TEST SET
# ----------------------------------------------------------

results_df = pd.DataFrame([
    log_results_test,
    rf_results_test,
    xgb_results_test
]).sort_values("AUC", ascending=False)

print("\n" + "=" * 80)
print("FINAL TEST SET MODEL COMPARISON")
print("=" * 80)
print(results_df[["Model", "AUC", "PR_AUC", "Precision", "Recall", "F1", "Threshold"]])

print("\nAUC compared to Logistic Regression:")
log_auc = log_results_test["AUC"]

for result in [rf_results_test, xgb_results_test]:
    diff = result["AUC"] - log_auc
    print(f"{result['Model']}: {result['AUC']:.4f}  (Δ vs Logistic Regression: {diff:+.4f})")


# ----------------------------------------------------------
# 13) FEATURE IMPORTANCE FOR ALL THREE MODELS
# ----------------------------------------------------------

importance_frames = []

for model_name, model in [
    ("Logistic Regression", log_model),
    ("Random Forest", rf_model),
    ("XGBoost", xgb_model)
]:
    importance_df = build_feature_importance_df(model_name, model, features_for_model)

    if importance_df is not None:
        importance_frames.append(importance_df)

        print("\n" + "=" * 80)
        print(f"TOP 10 FEATURES - {model_name}")
        print("=" * 80)
        print(importance_df.head(10))

feature_importance_all = pd.concat(importance_frames, ignore_index=True)


# ----------------------------------------------------------
# 14) PLOT TOP 10 FEATURE IMPORTANCE FOR EACH MODEL
# ----------------------------------------------------------

for model_name in feature_importance_all["model"].unique():
    plot_df = feature_importance_all[
        feature_importance_all["model"] == model_name
    ].head(10).sort_values("importance", ascending=True)

    plt.figure(figsize=(8, 5))
    plt.barh(plot_df["feature"], plot_df["importance"])
    plt.title(f"Top 10 Feature Importance - {model_name}")
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / f"feature_importance_{model_name.lower().replace(' ', '_')}.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.show()
    plt.close()


# ----------------------------------------------------------
# 15) SINGLE COMPARISON CHART FOR FINAL TEST METRICS
# ----------------------------------------------------------

comparison_metrics = ["AUC", "PR_AUC", "Precision", "Recall", "F1"]
metrics_plot_df = results_df[["Model"] + comparison_metrics].set_index("Model")

metrics_plot_df.plot(kind="bar", figsize=(10, 6))
plt.title("Final Test Model Performance Comparison")
plt.xlabel("Model")
plt.ylabel("Score")
plt.xticks(rotation=0)
plt.ylim(0, 1)
plt.legend(title="Metric")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "model_performance_comparison.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()


# ----------------------------------------------------------
# 16) ROC CURVE FOR ALL THREE MODELS ON TEST SET
# ----------------------------------------------------------

log_fpr, log_tpr, _ = roc_curve(y_test, log_test_pred_prob)
rf_fpr, rf_tpr, _ = roc_curve(y_test, rf_test_pred_prob)
xgb_fpr, xgb_tpr, _ = roc_curve(y_test, xgb_test_pred_prob)

plt.figure(figsize=(8, 6))
plt.plot(log_fpr, log_tpr, label=f"Logistic Regression (AUC = {log_results_test['AUC']:.4f})")
plt.plot(rf_fpr, rf_tpr, label=f"Random Forest (AUC = {rf_results_test['AUC']:.4f})")
plt.plot(xgb_fpr, xgb_tpr, label=f"XGBoost (AUC = {xgb_results_test['AUC']:.4f})")
plt.plot([0, 1], [0, 1], linestyle="--", label="Random Guess")
plt.title("ROC Curve Comparison - Final Test Set")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "roc_curve_comparison.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()


# ----------------------------------------------------------
# 17) PRECISION-RECALL CURVE FOR ALL THREE MODELS ON TEST
# ----------------------------------------------------------

log_precision_curve, log_recall_curve, _ = precision_recall_curve(y_test, log_test_pred_prob)
rf_precision_curve, rf_recall_curve, _ = precision_recall_curve(y_test, rf_test_pred_prob)
xgb_precision_curve, xgb_recall_curve, _ = precision_recall_curve(y_test, xgb_test_pred_prob)

plt.figure(figsize=(8, 6))
plt.plot(log_recall_curve, log_precision_curve, label=f"Logistic Regression (PR-AUC = {log_results_test['PR_AUC']:.4f})")
plt.plot(rf_recall_curve, rf_precision_curve, label=f"Random Forest (PR-AUC = {rf_results_test['PR_AUC']:.4f})")
plt.plot(xgb_recall_curve, xgb_precision_curve, label=f"XGBoost (PR-AUC = {xgb_results_test['PR_AUC']:.4f})")
plt.title("Precision-Recall Curve Comparison - Final Test Set")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.legend()
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "precision_recall_curve_comparison.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()


# ----------------------------------------------------------
# 18) THRESHOLD TUNING PLOTS ON VALIDATION SET
# ----------------------------------------------------------

plot_threshold_curve(log_threshold_df, "Logistic Regression")
plot_threshold_curve(rf_threshold_df, "Random Forest")
plot_threshold_curve(xgb_threshold_df, "XGBoost")

log_section_time("Feature importance and chart generation")


# ----------------------------------------------------------
# 19) BEST THRESHOLDS TABLE
# ----------------------------------------------------------

best_thresholds_df = pd.DataFrame([
    {"Model": "Logistic Regression", "Best_Threshold": log_best_threshold},
    {"Model": "Random Forest", "Best_Threshold": rf_best_threshold},
    {"Model": "XGBoost", "Best_Threshold": xgb_best_threshold}
])

# Save bundle with model + feature names + selected threshold
xgb_model_bundle = {
    "model": xgb_model,
    "feature_names": features_for_model,
    "best_threshold": xgb_best_threshold
}

xgb_bundle_path = OUTPUT_DIR / "xgb_churn_model_bundle.joblib"
joblib.dump(xgb_model_bundle, xgb_bundle_path)
print(f"Saved XGBoost model bundle to: {xgb_bundle_path}")

print("\n" + "=" * 80)
print("BEST THRESHOLDS SELECTED ON VALIDATION SET")
print("=" * 80)
print(best_thresholds_df)


# ----------------------------------------------------------
# 20) SAVE THRESHOLD TUNING TABLES
# ----------------------------------------------------------

all_thresholds_df = pd.concat(
    [log_threshold_df, rf_threshold_df, xgb_threshold_df],
    ignore_index=True
)


# ----------------------------------------------------------
# 21) SAVE ROW-LEVEL TEST RESULTS
# ----------------------------------------------------------

test_results = pd.DataFrame({
    "customer_unique_id": id_test.values,
    "actual_churn": y_test.values,
    "logistic_pred_prob": log_test_pred_prob,
    "logistic_pred_class": log_test_pred_class,
    "rf_pred_prob": rf_test_pred_prob,
    "rf_pred_class": rf_test_pred_class,
    "xgb_pred_prob": xgb_test_pred_prob,
    "xgb_pred_class": xgb_test_pred_class,
})


# ----------------------------------------------------------
# 21B) SCORE FULL DATASET FOR BUSINESS USE
# ----------------------------------------------------------

X_full_scored = X.copy()
X_full_scaled = scaler.transform(X_full_scored)

full_log_pred_prob = log_model.predict_proba(X_full_scaled)[:, 1]
full_rf_pred_prob = rf_model.predict_proba(X_full_scored)[:, 1]
full_xgb_pred_prob = xgb_model.predict_proba(X_full_scored)[:, 1]

full_scored = pd.DataFrame({
    "customer_unique_id": customer_ids.values,
    "actual_churn": y.values,
    "logistic_pred_prob": full_log_pred_prob,
    "logistic_pred_class": (full_log_pred_prob >= log_best_threshold).astype(int),
    "rf_pred_prob": full_rf_pred_prob,
    "rf_pred_class": (full_rf_pred_prob >= rf_best_threshold).astype(int),
    "xgb_pred_prob": full_xgb_pred_prob,
    "xgb_pred_class": (full_xgb_pred_prob >= xgb_best_threshold).astype(int),
    "churn_probability": full_xgb_pred_prob,
    "churn_prediction": (full_xgb_pred_prob >= xgb_best_threshold).astype(int),
    "model_name": "XGBoost",
})


# ----------------------------------------------------------
# 22) SAVE FILES
# ----------------------------------------------------------

test_results.to_csv(OUTPUT_DIR / "customer_churn_scores_test.csv", index=False)
full_scored.to_csv(OUTPUT_DIR / "customer_churn_scored_full.csv", index=False)
results_df.to_csv(OUTPUT_DIR / "model_comparison_metrics_final_test.csv", index=False)
feature_importance_all.to_csv(OUTPUT_DIR / "model_feature_importance.csv", index=False)
all_thresholds_df.to_csv(OUTPUT_DIR / "threshold_tuning_results_validation.csv", index=False)
best_thresholds_df.to_csv(OUTPUT_DIR / "best_thresholds_validation.csv", index=False)

print("Files saved to:")
print(OUTPUT_DIR)
print("- customer_churn_scores_test.csv")
print("- customer_churn_scored_full.csv")
print("- model_comparison_metrics_final_test.csv")
print("- model_feature_importance.csv")
print("- threshold_tuning_results_validation.csv")
print("- best_thresholds_validation.csv")
print("- xgb_churn_model.joblib")
print("- xgb_churn_model_bundle.joblib")
print("- feature_importance_logistic_regression.png")
print("- feature_importance_random_forest.png")
print("- feature_importance_xgboost.png")
print("- model_performance_comparison.png")
print("- roc_curve_comparison.png")
print("- precision_recall_curve_comparison.png")
print("- threshold_tuning_logistic_regression.png")
print("- threshold_tuning_random_forest.png")
print("- threshold_tuning_xgboost.png")

log_section_time("Saving outputs")

total_runtime = time.time() - script_start_time
print(f"\nTotal runtime: {total_runtime:.2f} seconds")