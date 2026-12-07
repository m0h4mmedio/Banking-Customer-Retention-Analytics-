import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score

st.set_page_config(
    page_title="Bank Retention & Engagement Analytics", page_icon="🏦", layout="wide"
)

st.markdown(
    """
<style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    div[data-testid="metric-container"] {
        background-color: #1E2129;
        border: 1px solid #2E3440;
        padding: 15px 20px;
        border-radius: 10px;
    }
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_data
def load_data():
    file_id = "1TpMEWG4De0sD_P7_VJ7HtjT_89jlJHpQ"
    data_url = f"https://drive.google.com/uc?export=download&id={file_id}"
    df = pd.read_csv(data_url)
    df = df.drop_duplicates().copy()

    bal_75 = df["Balance"].quantile(0.75)
    sal_75 = df["EstimatedSalary"].quantile(0.75)
    cred_60 = df["CreditScore"].quantile(0.60)

    df["Balance_Category"] = pd.qcut(
        df["Balance"],
        q=5,
        labels=["Low", "Medium", "High", "Very High"],
        duplicates="drop",
    )

    df["Balance_Salary_Ratio"] = (df["Balance"] / df["EstimatedSalary"]).round(2)
    df["salary_balance_mismatch"] = np.where(
        (df["EstimatedSalary"] > sal_75) & (df["Balance"] == 0), 1, 0
    )

    df["cross_sell_targets"] = np.where(
        (df["IsActiveMember"] == 1)
        & (df["NumOfProducts"] == 1)
        & (df["CreditScore"] >= cred_60)
        & (df["Exited"] == 0),
        1,
        0,
    )

    df["high_value_customers"] = np.where(
        (df["Balance"] > bal_75)
        & (df["NumOfProducts"] >= 2)
        & (df["Tenure"] >= 5)
        & (df["Exited"] == 0),
        1,
        0,
    )

    df["low_engagement_customers"] = np.where(
        (df["NumOfProducts"] <= 2) & (df["IsActiveMember"] == 0) & (df["Exited"] == 0),
        1,
        0,
    )

    df["at_risk_premium"] = np.where(
        (df["high_value_customers"] == 1) & (df["low_engagement_customers"] == 1), 1, 0
    )

    df["is_sticky"] = np.where(
        (df["IsActiveMember"] == 1) & (df["NumOfProducts"] == 2) & (df["Tenure"] >= 5),
        1,
        0,
    )

    df["Engagement_Score"] = (
        df["IsActiveMember"] + (df["NumOfProducts"] == 2).astype(int) + df["HasCrCard"]
    )
    tier_map = {
        0: "0 - Dormant",
        1: "1 - Low Engagement",
        2: "2 - Moderate Engagement",
        3: "3 - High Engagement (Sticky)",
    }
    df["Engagement_Tier"] = df["Engagement_Score"].map(tier_map)

    df["relationship_strength_index"] = (
        (df["IsActiveMember"] * 2)
        + np.where(df["NumOfProducts"] == 2, 2, 1)
        + df["HasCrCard"]
    )

    return df


@st.cache_resource
def train_model(df):
    features = [
        "CreditScore",
        "Geography",
        "Gender",
        "Age",
        "Tenure",
        "Balance",
        "NumOfProducts",
        "HasCrCard",
        "IsActiveMember",
        "EstimatedSalary",
    ]
    X = df[features]
    y = df["Exited"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    num_cols = [
        "CreditScore",
        "Age",
        "Tenure",
        "Balance",
        "NumOfProducts",
        "EstimatedSalary",
    ]
    cat_cols = ["Geography", "Gender", "HasCrCard", "IsActiveMember"]

    preprocessor = ColumnTransformer(
        [
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(drop="first"), cat_cols),
        ]
    )

    model = Pipeline(
        [("prep", preprocessor), ("clf", LogisticRegression(C=1.0, max_iter=1000))]
    )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": round(accuracy_score(y_test, y_pred) * 100, 2),
        "roc_auc": round(roc_auc_score(y_test, y_prob), 3),
        "features": features,
    }
    return model, metrics


df = load_data()
churn_model, model_metrics = train_model(df)

# Sidebar Filters
st.sidebar.header("Cohort Filters")

selected_geo = st.sidebar.multiselect(
    "Geography",
    options=sorted(df["Geography"].unique()),
    default=sorted(df["Geography"].unique()),
)

activity_filter = st.sidebar.radio(
    "Member Activity",
    options=["All Customers", "Active Only", "Inactive Only"],
    index=0,
)

prod_range = st.sidebar.slider(
    "Number of Products", min_value=1, max_value=4, value=(1, 4)
)

min_balance = st.sidebar.slider(
    "Minimum Balance ($)",
    min_value=0,
    max_value=int(df["Balance"].max()),
    value=0,
    step=5000,
)

min_salary = st.sidebar.slider(
    "Minimum Estimated Salary ($)",
    min_value=0,
    max_value=int(df["EstimatedSalary"].max()),
    value=0,
    step=5000,
)

filtered_df = df[
    (df["Geography"].isin(selected_geo))
    & df["NumOfProducts"].between(prod_range[0], prod_range[1])
    & (df["Balance"] >= min_balance)
    & (df["EstimatedSalary"] >= min_salary)
].copy()

if activity_filter == "Active Only":
    filtered_df = filtered_df[filtered_df["IsActiveMember"] == 1]
elif activity_filter == "Inactive Only":
    filtered_df = filtered_df[filtered_df["IsActiveMember"] == 0]

st.sidebar.markdown("---")
st.sidebar.info(f"Filtered Customers: {len(filtered_df):,} / {len(df):,}")

# Main Dashboard
head_col1, head_col2 = st.columns([0.08, 0.92])
with head_col1:
    st.image("logo.svg", width=65)
with head_col2:
    st.title("Customer Engagement & Product Utilization Analytics")
    st.caption("European Central Bank | Behavioral Retention Strategy & Relationship Strength Dashboard")

# KPIs
active_churn = filtered_df[filtered_df["IsActiveMember"] == 1]["Exited"].mean()
inactive_churn = filtered_df[filtered_df["IsActiveMember"] == 0]["Exited"].mean()
err_val = (
    f"{(inactive_churn / active_churn):.2f}x"
    if (active_churn and not np.isnan(inactive_churn) and active_churn > 0)
    else "N/A"
)

loyalty_rate = (1 - filtered_df["Exited"].mean()) * 100

bal_75_cohort = df["Balance"].quantile(0.75)
hb_disengaged = filtered_df[
    (filtered_df["Balance"] >= bal_75_cohort) & (filtered_df["IsActiveMember"] == 0)
]
hb_dis_rate = (
    f"{(hb_disengaged['Exited'].mean() * 100):.1f}%"
    if len(hb_disengaged) > 0
    else "0.0%"
)

no_cc_churn = filtered_df[filtered_df["HasCrCard"] == 0]["Exited"].mean() * 100
has_cc_churn = filtered_df[filtered_df["HasCrCard"] == 1]["Exited"].mean() * 100
cc_diff = (
    f"{(no_cc_churn - has_cc_churn):+.2f}%"
    if (not np.isnan(no_cc_churn) and not np.isnan(has_cc_churn))
    else "N/A"
)

avg_rsi = filtered_df["relationship_strength_index"].mean()

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Engagement Retention Ratio", err_val)
k2.metric("Overall Loyalty Rate", f"{loyalty_rate:.1f}%")
k3.metric("High-Balance Disengaged Churn", hb_dis_rate)
k4.metric("Credit Card Churn Impact", cc_diff)
k5.metric("Avg Relationship Strength", f"{avg_rsi:.2f} / 5.0")

st.markdown("---")

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "Engagement & Churn Overview",
        "Product Utilization",
        "High-Value Disengaged Detector",
        "ML Reliability & Churn Predictor",
    ]
)

with tab1:
    c1, c2 = st.columns(2)

    with c1:
        eng_summary = filtered_df.groupby("Engagement_Tier", as_index=False).agg(
            Customers=("CustomerId", "count"),
            Churn_Rate=("Exited", lambda x: round(x.mean() * 100, 2)),
        )
        fig_eng = px.bar(
            eng_summary,
            x="Engagement_Tier",
            y="Churn_Rate",
            text="Churn_Rate",
            color="Churn_Rate",
            color_continuous_scale="Tealgrn_r",
            title="Churn Rate (%) Across Engagement Tiers",
        )
        fig_eng.update_traces(texttemplate="%{text}%", textposition="outside")
        fig_eng.update_layout(
            yaxis_title="Churn Rate (%)", xaxis_title="", showlegend=False
        )
        st.plotly_chart(fig_eng, use_container_width=True)

    with c2:
        bal_act = filtered_df.groupby(
            ["Balance_Category", "IsActiveMember"], observed=True, as_index=False
        ).agg(Churn_Rate=("Exited", lambda x: round(x.mean() * 100, 2)))
        bal_act["Status"] = bal_act["IsActiveMember"].map({0: "Inactive", 1: "Active"})
        fig_bal = px.bar(
            bal_act,
            x="Balance_Category",
            y="Churn_Rate",
            color="Status",
            barmode="group",
            text="Churn_Rate",
            color_discrete_map={"Inactive": "#EF553B", "Active": "#00CC96"},
            title="Churn Rate by Balance Segment & Activity",
        )
        fig_bal.update_traces(texttemplate="%{text}%", textposition="outside")
        fig_bal.update_layout(
            yaxis_title="Churn Rate (%)", xaxis_title="Balance Category"
        )
        st.plotly_chart(fig_bal, use_container_width=True)

    st.subheader("Sticky Customer Profile Comparison")
    sticky_comp = filtered_df.groupby("is_sticky", as_index=False).agg(
        Customers=("CustomerId", "count"),
        Churn_Rate_Pct=("Exited", lambda x: round(x.mean() * 100, 2)),
        Avg_Balance=("Balance", lambda x: round(x.mean(), 2)),
        Avg_Tenure=("Tenure", lambda x: round(x.mean(), 1)),
        Avg_CreditScore=("CreditScore", lambda x: round(x.mean(), 0)),
    )
    sticky_comp["Profile"] = sticky_comp["is_sticky"].map(
        {1: "Sticky (Active + 2 Products + Tenure >= 5)", 0: "Non-Sticky"}
    )
    st.dataframe(
        sticky_comp[
            [
                "Profile",
                "Customers",
                "Churn_Rate_Pct",
                "Avg_Balance",
                "Avg_Tenure",
                "Avg_CreditScore",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )

with tab2:
    p1, p2 = st.columns(2)

    with p1:
        prod_df = filtered_df.groupby("NumOfProducts", as_index=False).agg(
            Customers=("CustomerId", "count"),
            Churn_Rate=("Exited", lambda x: round(x.mean() * 100, 2)),
            Loyalty_Rate=("Exited", lambda x: round((1 - x.mean()) * 100, 2)),
        )
        fig_prod = px.bar(
            prod_df,
            x="NumOfProducts",
            y="Churn_Rate",
            text="Churn_Rate",
            color="NumOfProducts",
            color_continuous_scale="Viridis",
            title="Product Depth vs. Customer Churn Rate",
        )
        fig_prod.update_traces(texttemplate="%{text}%", textposition="outside")
        fig_prod.update_layout(
            xaxis=dict(dtick=1), yaxis_title="Churn Rate (%)", coloraxis_showscale=False
        )
        st.plotly_chart(fig_prod, use_container_width=True)

    with p2:
        rsi_df = filtered_df.groupby("relationship_strength_index", as_index=False).agg(
            Customers=("CustomerId", "count"),
            Churn_Rate=("Exited", lambda x: round(x.mean() * 100, 2)),
        )
        fig_rsi = px.line(
            rsi_df,
            x="relationship_strength_index",
            y="Churn_Rate",
            markers=True,
            text="Churn_Rate",
            title="Relationship Strength Index vs. Churn Rate",
        )
        fig_rsi.update_traces(
            textposition="top center", line=dict(width=3, color="#636EFA")
        )
        fig_rsi.update_layout(
            xaxis=dict(dtick=1),
            yaxis_title="Churn Rate (%)",
            xaxis_title="Relationship Strength Score",
        )
        st.plotly_chart(fig_rsi, use_container_width=True)

with tab3:
    segment_choice = st.selectbox(
        "Target Retention Segment",
        options=[
            "At-Risk Premium Customers (High Balance + Inactive + Retained)",
            "Cross-Sell Targets (Active + 1 Product + High Credit Score)",
            "Salary-Balance Mismatch (Top 25% Salary + $0 Balance)",
        ],
    )
    if segment_choice.startswith("At-Risk Premium"):
        target_df = filtered_df[filtered_df["at_risk_premium"] == 1]
    elif segment_choice.startswith("Cross-Sell"):
        target_df = filtered_df[filtered_df["cross_sell_targets"] == 1]
    else:
        target_df = filtered_df[filtered_df["salary_balance_mismatch"] == 1]

    m1, m2, m3 = st.columns(3)
    m1.metric("Target Customers", f"{len(target_df):,}")
    m2.metric("Total Balance", f"${target_df['Balance'].sum():,.0f}")
    m3.metric(
        "Avg Credit Score",
        f"{target_df['CreditScore'].mean():.0f}" if len(target_df) > 0 else "N/A",
    )

    display_cols = [
        "CustomerId",
        "Surname",
        "Geography",
        "Age",
        "Tenure",
        "Balance",
        "EstimatedSalary",
        "NumOfProducts",
        "IsActiveMember",
        "relationship_strength_index",
        "Exited",
    ]
    st.dataframe(target_df[display_cols], use_container_width=True, hide_index=True)
    csv_data = target_df[display_cols].to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Segment CSV",
        data=csv_data,
        file_name="target_segment.csv",
        mime="text/csv",
    )

with tab4:
    st.subheader("Customer Reliability & Churn Prediction (Logistic Regression)")
    st.caption(
        f"Test Accuracy: {model_metrics['accuracy']}% | ROC-AUC: {model_metrics['roc_auc']}"
    )

    mode = st.radio(
        "Prediction Mode",
        options=["Random Customer from Cohort", "Custom Customer Inputs"],
        horizontal=True,
    )

    if mode == "Random Customer from Cohort":
        if "random_cust" not in st.session_state or st.button(
            "Pick Another Random Customer"
        ):
            st.session_state.random_cust = filtered_df.sample(1)

        cust = st.session_state.random_cust
        if cust.empty:
            cust = filtered_df.sample(1)

        input_df = cust[model_metrics["features"]]
        st.dataframe(
            cust[
                [
                    "CustomerId",
                    "Surname",
                    "Geography",
                    "Gender",
                    "Age",
                    "Tenure",
                    "Balance",
                    "NumOfProducts",
                    "HasCrCard",
                    "IsActiveMember",
                    "EstimatedSalary",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )
    else:
        col_a, col_b, col_c = st.columns(3)

        with col_a:
            sim_geo = st.selectbox("Geography", ["France", "Germany", "Spain"])
            sim_gender = st.selectbox("Gender", ["Female", "Male"])
            sim_age = st.slider("Age", 18, 90, 38)
            sim_credit = st.slider("Credit Score", 350, 850, 650)

        with col_b:
            sim_tenure = st.slider("Tenure (Years)", 0, 10, 5)
            sim_products = st.selectbox("Number of Products", [1, 2, 3, 4], index=1)
            sim_active = st.selectbox(
                "Is Active Member",
                [0, 1],
                index=1,
                format_func=lambda x: "Active (1)" if x == 1 else "Inactive (0)",
            )

        with col_c:
            sim_card = st.selectbox(
                "Has Credit Card",
                [0, 1],
                index=1,
                format_func=lambda x: "Yes (1)" if x == 1 else "No (0)",
            )
            sim_balance = st.number_input(
                "Account Balance ($)",
                min_value=0.0,
                max_value=260000.0,
                value=85000.0,
                step=5000.0,
            )
            sim_salary = st.number_input(
                "Estimated Salary ($)",
                min_value=0.0,
                max_value=200000.0,
                value=100000.0,
                step=5000.0,
            )

        input_df = pd.DataFrame(
            [
                {
                    "CreditScore": sim_credit,
                    "Geography": sim_geo,
                    "Gender": sim_gender,
                    "Age": sim_age,
                    "Tenure": sim_tenure,
                    "Balance": sim_balance,
                    "NumOfProducts": sim_products,
                    "HasCrCard": sim_card,
                    "IsActiveMember": sim_active,
                    "EstimatedSalary": sim_salary,
                }
            ]
        )

    churn_prob = float(churn_model.predict_proba(input_df)[0, 1] * 100)
    reliability_score = round(100 - churn_prob, 1)
    churn_prob_rounded = round(churn_prob, 1)

    res1, res2 = st.columns([1, 1.3])

    with res1:
        if churn_prob_rounded >= 50:
            st.error(f"High Churn Risk ({churn_prob_rounded}% Churn Probability)")
            st.write(
                "Customer is likely to churn. Prioritize immediate retention outreach."
            )
        elif churn_prob_rounded >= 25:
            st.warning(f"Moderate Risk ({churn_prob_rounded}% Churn Probability)")
            st.write("Moderately reliable, but vulnerable if activity drops.")
        else:
            st.success(f"Reliable Customer ({reliability_score}% Reliability Score)")
            st.write("Low churn probability. Strong candidate for loyalty rewards.")

        st.metric(
            "Reliability Score",
            f"{reliability_score}%",
            delta=f"-{churn_prob_rounded}% Churn Risk",
            delta_color="inverse",
        )

    with res2:
        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=reliability_score,
                number={"suffix": "%"},
                title={"text": "Customer Reliability Score"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {
                        "color": (
                            "#00CC96"
                            if reliability_score >= 75
                            else "#FFA15A" if reliability_score >= 50 else "#EF553B"
                        )
                    },
                    "steps": [
                        {"range": [0, 50], "color": "rgba(239, 85, 59, 0.2)"},
                        {"range": [50, 75], "color": "rgba(255, 161, 90, 0.2)"},
                        {"range": [75, 100], "color": "rgba(0, 204, 150, 0.2)"},
                    ],
                },
            )
        )
        fig_gauge.update_layout(height=280, margin=dict(l=20, r=20, t=50, b=20))
        st.plotly_chart(fig_gauge, use_container_width=True)
