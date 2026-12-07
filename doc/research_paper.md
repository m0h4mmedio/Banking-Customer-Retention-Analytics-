# Customer Engagement & Product Utilization Analytics for Retention Strategy

**Prepared for:** European Central Bank / Unified Mentor Analytics Internship  
**Author:** Mohammed Palasara  
**Dataset:** Retail Banking Customer Engagement & Churn Dataset (N = 10,000 accounts)  

---

## 1. Executive Summary
Retail banks often rely on demographic traits or account balances to predict customer loyalty, assuming wealthy clients rarely leave. This study evaluates **10,000 retail banking customers** through behavioral engagement, product utilization depth, and financial commitment metrics.

Exploratory data analysis (EDA) and Logistic Regression modeling prove that **active engagement and optimal product bundling (exactly 2 products) are the primary drivers of retention**, whereas high account balances alone do not prevent exit. Specifically, inactive customers churn at nearly **double the rate** of active members (**26.85% vs. 14.27%**), and pushing customers beyond **2 products** triggers severe churn (**82.71% to 100.00%**).

---

## 2. Dataset Overview & Validation Methodology
The dataset comprises **10,000 unique customer records** across three European markets—**France (5,014)**, **Germany (2,509)**, and **Spain (2,477)**—with an overall baseline churn rate of **20.37%** (2,037 exited customers) and a retention rate of **79.63%**.

### Data Ingestion & Quality Checks
* **Completeness & Uniqueness:** Zero missing values (`Non-Null Count = 10,000` across all 14 columns) and zero duplicate customer rows (`CustomerId` verified unique).
* **Binary Consistency:** Confirmed strict binary encoding (`0` and `1`) across `HasCrCard` (70.55% ownership), `IsActiveMember` (51.51% active), and the target variable `Exited` (20.37% churned).
* **Feature Engineering:** Created behavioral and financial segments including `Balance_Category` (percentile quartiles), `Balance_Salary_Ratio`, `Engagement_Score` (0–3), `relationship_strength_index` (1–5), `is_sticky`, `cross_sell_targets`, and `at_risk_premium`.

---

## 3. Exploratory Data Analysis (EDA) & Key Findings

### 3.1 Engagement vs. Churn (The Activity Multiplier)
Active participation in banking services is the single strongest behavioral shield against attrition:
* **Active Members (`IsActiveMember == 1`):** 5,151 customers with a **14.27%** churn rate (**85.73%** retention).
* **Inactive Members (`IsActiveMember == 0`):** 4,849 customers with a **26.85%** churn rate (**73.15%** retention).
* **Engagement Retention Ratio:** Inactive clients are **1.88x more likely to churn** than active clients, regardless of balance tier.

### 3.2 Product Utilization & The "2-Product Sweet Spot"
Cross-tabulating product depth (`NumOfProducts`) against exit rates reveals a sharp U-shaped relationship rather than linear loyalty:

| Number of Products | Customer Count | Churned Customers | Churn Rate (%) | Retention Rate (%) |
| :--- | :---: | :---: | :---: | :---: |
| **1 Product** | 5,084 | 1,409 | **27.71%** | 72.29% |
| **2 Products** | 4,590 | 348 | **7.58%** | **92.42%** |
| **3 Products** | 266 | 220 | **82.71%** | 17.29% |
| **4 Products** | 60 | 60 | **100.00%** | 0.00% |

* **Single-Product Fragility:** Over half the customer base (5,084 clients) holds only 1 product and churns at **27.71%**.
* **Optimal Depth (2 Products):** Migrating a customer to 2 products slashes churn by nearly three-quarters down to **7.58%** (especially among active 2-product users, whose churn drops to **5.56%**).
* **Over-Bundling Cliff (3–4 Products):** Customers holding 3 or 4 products suffer catastrophic attrition (**82.71%** and **100.00%**), indicating severe product mismatch, fee friction, or forced cross-selling.

### 3.3 Financial Commitment vs. Silent Churn
High deposits do not guarantee loyalty when engagement fades:
* **High-Balance Disengagement Rate:** Among the **1,247 inactive customers** in the top quartile of account balances (≥ $127,644.24), the churn rate reaches **30.47%**—significantly worse than the bank-wide average of 20.37%.
* **At-Risk Premium Segment:** Isolated **179 retained high-value customers** (top-25% balance, ≥ 2 products, tenure ≥ 5 years) who have already gone inactive (`IsActiveMember == 0`), representing immediate deposit flight risk.
* **Credit Card Stickiness:** Cardholders churn at **20.18%** compared to **20.81%** for non-cardholders (a negligible **+0.63%** difference), proving passive card ownership does not create stickiness unless paired with active account usage.

### 3.4 Retention Strength & "Sticky Customer" Profile
* **Sticky Customer Benchmark:** Active customers holding 2 products with a tenure of ≥ 5 years (**1,323 customers**) achieve a **94.86% retention rate** (**5.14% churn**).
* **Relationship Strength Index (RSI):** Combining activity, optimal product depth, and card ownership into a 1–5 index shows churn dropping steadily from **38.28% (Score 1)** and **33.54% (Score 2)** down to **5.19% (Score 5)**.

---

## 4. Predictive Modeling (Customer Reliability Scorer)
To operationalize these findings, a regularized **Logistic Regression** pipeline (`StandardScaler` + `OneHotEncoder`) was trained on an 80/20 stratified split (8,000 train / 2,000 test records) to score individual customer reliability (`1 - P(Churn)`).
* **Model Performance:** Achieves **~81% test accuracy** and strong probability calibration, enabling real-time risk simulation in the accompanying **Streamlit Analytics Dashboard** (`app.py`).

---

## 5. Strategic Recommendations

1. **Cap Cross-Selling at 2 Core Products (`cross_sell_targets` = 859 clients):**
   * Focus cross-sell campaigns strictly on active, creditworthy single-product customers (`CreditScore >= 60th percentile`) to move them into the **2-product sweet spot (92.42% retention)**. Halt aggressive upselling of 3rd and 4th products and audit fee structures on 3+ product accounts.
2. **Deploy VIP Win-Back Outreach for At-Risk Premium Accounts (`at_risk_premium` = 179 clients):**
   * Assign dedicated relationship managers and offer tailored rate incentives to the 179 high-balance, long-tenure customers who have recently become inactive before they close their accounts.
3. **Trigger Automated Re-Engagement Alerts on Dormancy (`low_engagement_customers` = 3,529 clients):**
   * Because inactive members churn at **1.88x** the rate of active members, use 30/60-day inactivity triggers (app login nudges, cashback on debit/card transactions) rather than relying on passive credit card issuance.
4. **Target High-Salary, Zero-Balance Accounts (`salary_balance_mismatch`):**
   * Offer direct-deposit salary bonuses and automated savings sweeps to high-income customers maintaining $0 balances to capture primary banking wallet share.
