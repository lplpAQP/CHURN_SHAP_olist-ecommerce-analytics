# Olist Customer Churn and CLV Analytics

## Overview
This project builds an end-to-end customer analytics pipeline using the Olist e-commerce dataset. The work includes SQL-based feature engineering, churn prediction, customer lifetime value (CLV) modeling, SHAP explainability, and business-oriented outputs for decision support.

## Business Problem
E-commerce businesses need to identify customers at risk of churn, estimate future customer value, and prioritize retention strategies efficiently. This project demonstrates how predictive analytics can support those goals.

## Objectives
- Build a customer-level analytical base table from transactional data
- Predict churn risk
- Estimate customer lifetime value
- Interpret model behavior using SHAP
- Produce business-facing outputs and dashboards

## Dataset
The project uses the public Olist dataset, which includes customers, orders, payments, reviews, products, and sellers.

## Methodology
1. SQL feature engineering
2. Churn label construction
3. Predictive modeling in Python
4. CLV estimation
5. SHAP explainability
6. Business interpretation and reporting

## Repository Structure

```text
olist-ecommerce-analytics/
├── README.md
├── .gitignore
├── requirements.txt
├── LICENSE
│
├── data/
│   ├── raw/
│   │   ├── olist_customers_dataset.csv
│   │   ├── olist_geolocation_dataset.csv
│   │   ├── olist_order_items_dataset.csv
│   │   ├── olist_order_payments_dataset.csv
│   │   ├── olist_order_reviews_dataset.csv
│   │   ├── olist_order_reviews_dataset_utf8.csv
│   │   ├── olist_orders_dataset.csv
│   │   ├── olist_products_dataset.csv
│   │   ├── olist_sellers_dataset.csv
│   │   └── product_category_name_translation.csv
│   ├── interim/
│   └── processed/
│
├── sql/
│   ├── 01_schema/
│   ├── 02_exploration/
│   ├── 03_feature_engineering/
│   ├── 04_analysis/
│   └── 05_python_prep/
│
├── src/
│   ├── churn/
│   ├── segmentation/
│   ├── clv/
│   ├── health_score/
│   ├── shap/
│   └── utils/
│
├── outputs/
│   ├── churn_models/
│   ├── customer_health_score/
│   ├── customer_live_value/
│   ├── customer_segmentation/
│   ├── lift_gain_table/
│   ├── risk_value_segmentation/
│   └── SHAP/
│       ├── churn/
│       └── clv/
│
└── docs/
```

## Key Outputs
- Churn scores
- Customer segmentation
- CLV predictions
- SHAP importance plots
- Business explanations

## How to Run
Extraction:
-----------
Download Link: https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce
Extract Files usign Power Shell:
mkdir C:\data\olist
Expand-Archive -Path "C:\Users\<your_path>\olist.zip" -DestinationPath "C:\Users\<your_path>"
dir C:\Users\<your_path>


Running Models:
--------------
0.	churn_prediction_model_updated_v2.py
python "C:\Users\<your_path>\churn_prediction_model_updated_v2.py"

1.	Lift_Gain_Chart_standalone.py:
python Lift_Gain_Chart_standalone.py --input-csv "C:\Users\<your_path>\customer_features_ml.csv" --model-path "C:\Users\<your_path>\xgb_churn_model_bundle.joblib" --output-dir "C:\Users\<your_path>"

2.	risk_value_segmentation_standalone.py
python Risk_Value_Segmentation_standalone.py --input-csv "C:\Users\<your_path>\customer_features_ml.csv" --model-path "C:\Users\<your_path>\xgb_churn_model_bundle.joblib"

3.	customer_health_score_standalone.py
python "C:\Users\<your_path>\Customer_Health_Score_standalone.py" `
  --input-folder "C:\Users\<your_path>" `
  --model-path "C:\Users\<your_path>"

4.	CHS_Dashboard_standalone.py
python "C:\Users\<your_path>\CHS_Dashboard_standalone.py" `
  --output-folder "C:\Users\<your_path>"

5.	 customer_segmentation_model_standalone.py
python "C:\Users\<your_path>\customer_segmentation_model_standalone.py" --input "C:\Users\<your_path>\customer_features_ml.csv"

6	customer_Executive_Dashboard_Standalone.py
python "C:\Users\<your_path>\Segmentation_Executive_Dashboard_Standalone.py" --output-dir "C:\Users\<your_path>" --open-browser

7.	customer_lifetime_value_standalone.py
python "C:\Users\<your_path>\customer_lifetime_value_standalone.py" --input-path "C:\Users\<your_path>\customer_features_ml" --output-dir "C:\Users\<your_path>"

8. 	clv_vs_risk_visualization_standalone.py
python "C:\Users\<your_path>\clv_vs_risk_visualization_standalone.py" --clv-path "C:\Users\<your_path>\customer_clv_scored.csv" --churn-path "C:\Users\<your_path>\customer_churn_scored_full.csv" --output-dir "C:\Users\<your_path>"

9.	churn_shap_analysis_standalone.py
python "C:\Users\<your_path>\churn_shap_analysis_standalone.py" `
  --features-file "D:\LPLP\PROJECTS\Customer_Segmentation\customer_features_ml.csv" `
  --bundle-file "C:\Users\<your_path>\xgb_churn_model_bundle.joblib" `
  --scored-file "C:\Users\<your_path>\customer_churn_scored_full.csv" `
  --output-dir "C:\Users\<your_path>"

10. 	clv_shap_analysis_standalone.py
python "C:\Users\<your_path>\clv_shap_analysis_standalone.py" `
  --features-file "C:\Users\<your_path>\customer_features_ml.csv" `
  --model-file "C:\Users\<your_path>\clv_xgboost_model.joblib" `
  --output-dir "C:\Users\<your_path>"

## Key Insights
The Olist analysis shows that customers are not equally valuable. Segmentation results indicate that a relatively small share of customers contributes a large portion of revenue, while many others purchase infrequently and generate lower overall value.

Churn modeling suggests that customer inactivity is one of the strongest early warning signals of disengagement. In practical terms, the longer a customer goes without purchasing, the greater the likelihood that they may not return.

CLV results add an important business layer by showing that some of the most valuable customers are also exposed to elevated churn risk. This means retention efforts should not only focus on high spenders, but specifically on high-value customers whose future contribution is at risk.

When segmentation, churn prediction, and CLV are viewed together, they provide a more complete decision framework. Olist can use these outputs to prioritize retention for high-value at-risk customers, strengthen engagement with medium-potential customers, and reduce unnecessary effort on low-value low-engagement groups.

Overall, the outputs support a more targeted and profitable customer strategy for Olist. Rather than applying the same approach to all customers, the business can use analytics to tailor actions by customer type, improving retention, marketing efficiency, and long-term customer value.

## Limitations
- A key limitation of the churn prediction model is that the current churn flag is highly correlated with some of the strongest input variables, especially recency-related measures. This suggests potential target leakage, where the model may be capturing patterns embedded in the target definition rather than true forward-looking churn behavior.

- For this reason, the churn results should be interpreted carefully and considered preliminary. A second version of the model will review the churn flag logic and feature design to improve validity and robustness.

- CLV estimates depend on available transaction history
- Public dataset may not represent all production environments

## Future Work
- Refine the forward-looking churn label to reduce the overlap between the target definition and the strongest predictor variables, especially recency- and inactivity-based features, so that the model better reflects true future churn behavior.

- Revisit the churn modeling pipeline in a second version to test alternative feature sets, reduce potential target leakage, and improve the robustness and interpretability of the results.

- Extend the analysis with survival analysis or time-to-event modeling to better understand not only whether customers are likely to churn, but also when churn is most likely to occur.

- Add retention action simulation to estimate the potential business impact of different interventions, such as targeting high-value at-risk customers with promotions, personalized communication, or reactivation campaigns.

- Expand future customer segmentation by incorporating regional differentiation, which could reveal differences in customer behavior, value, and retention patterns across states or cities in Brazil.

- Extend segmentation across a larger time span to capture longer-term customer lifecycle dynamics and test whether segment membership remains stable or changes over time as customers mature, disengage, or reactivate.
