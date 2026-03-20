CLV SHAP ANALYSIS OUTPUTS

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
- spend_per_day
- orders_per_month
- customer_lifetime_days
- spend_per_order
- avg_order_value
- recency_days
- avg_installments
- avg_days_between_orders
- avg_delivery_delay_days
- avg_review_score

Notes:
- SHAP was computed on the trained CLV XGBoost model
- Positive SHAP values push predictions toward higher CLV
- Negative SHAP values push predictions toward lower CLV
