CHURN SHAP ANALYSIS OUTPUTS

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
- order_count
- recency_days
- product_diversity
- spend_per_day
- total_spent
- spend_per_order
- avg_installments
- min_days_between_orders
- orders_per_month
- avg_order_value

Notes:
- SHAP was computed on the trained XGBoost model from xgb_churn_model_bundle.joblib
- Feature preparation reproduced the churn training logic before explanation
- Positive SHAP values push predictions toward higher churn risk
- Negative SHAP values push predictions toward lower churn risk
