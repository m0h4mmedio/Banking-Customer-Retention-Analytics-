# 🏦 Customer Engagement & Product Utilization Analytics

Interactive **Streamlit** analytics dashboard and **Logistic Regression** reliability predictor evaluating retail bank customer retention through behavioral engagement, product utilization depth, and financial commitment.

## 📌 Project Overview
Banks often assume high balances or credit card ownership guarantee customer loyalty. Analyzing **10,000 retail banking records** across France, Germany, and Spain reveals that **daily account activity** and **optimal product depth (2 products)** drive retention—while over-bundling (3–4 products) and high-balance dormancy drive severe churn.

### Key Insights
* **Engagement Retention Ratio (`1.88x`):** Inactive customers churn at **26.85%** compared to **14.27%** for active members.
* **The 2-Product Sweet Spot:** Retention peaks at **92.42%** for 2-product customers (vs. **72.29%** for 1 product), while 3+ products trigger an **82.71%–100%** churn spike.
* **High-Balance Disengagement (`30.47%` churn):** Top-quartile balance holders who go inactive churn well above the 20.37% baseline.
* **Sticky Customer Profile:** Active members holding 2 products with tenure $\ge 5$ years achieve **94.86% retention**.

## 🚀 Dashboard Features (`app.py`)
* **Dynamic Cohort Filters:** Filter live by Geography, Activity Status, Product Count, Minimum Balance, and Salary.
* **5 Live Retention KPIs:** Engagement Retention Ratio, Overall Loyalty Rate, High-Balance Disengagement Churn, Credit Card Churn Impact, and Relationship Strength Index (1–5).
* **Actionable Segment Detector & CSV Export:** Isolate and export **At-Risk Premium Customers** (179), **Cross-Sell Targets** (859), and **Salary-Balance Mismatch** accounts.
* **ML Reliability & Churn Predictor:** Scikit-Learn Logistic Regression pipeline predicting individual customer Reliability Scores (`0–100%`) on random cohort samples or custom What-If inputs.

## 🛠️ Tech Stack
* **Python**, **Pandas**, **NumPy**
* **Streamlit** & **Plotly** (Interactive Charts & Gauge Visualizations)
* **Scikit-Learn** (Logistic Regression, StandardScaler, OneHotEncoder)

## 💻 Run Locally
```bash
git clone https://github.com/m0h4mmedio/Banking-Customer-Retention-Analytics-
cd Banking-Customer-Retention-Analytics-
pip install -r requirements.txt
streamlit run app.py
```
