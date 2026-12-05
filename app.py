import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import plotly.express as px
from pathlib import Path

# PAGE CONFIGURATION

st.set_page_config(
    page_title="Bank Customer Churn Risk Dashboard",
    layout="wide"
)

# PATHS

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "European_Bank.csv"
MODEL_PATH = BASE_DIR / "models" / "gradient_boosting_churn_model.pkl"

# LOAD DATA

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


# LOAD MODEL

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


df = load_data()
model = load_model()


# TITLE

st.title("Bank Customer Churn Risk Dashboard")

st.markdown(
    """
    **Predictive Modeling and Risk Scoring for Bank Customer Churn**

    Analyze customer churn patterns, evaluate model performance,
    calculate individual churn risk, and perform what-if analysis.
    """
)

st.divider()


# SIDEBAR

st.sidebar.header("Dashboard Navigation")

section = st.sidebar.radio(
    "Select Section",
    [
        "Overview",
        "Churn Analysis",
        "Model Performance",
        "Risk Calculator",
        "What-if Simulator",
        "Feature Importance",
        "Executive Summary"
    ]
)


# OVERVIEW

if section == "Overview":

    st.header("Customer Overview")

    total_customers = len(df)
    churned = int(df["Exited"].sum())
    retained = total_customers - churned
    churn_rate = (churned / total_customers) * 100

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Customers", f"{total_customers:,}")
    col2.metric("Churned Customers", f"{churned:,}")
    col3.metric("Retained Customers", f"{retained:,}")
    col4.metric("Churn Rate", f"{churn_rate:.2f}%")

    st.subheader("Customer Churn Distribution")

    churn_counts = df["Exited"].value_counts()

    fig = px.pie(
        values=churn_counts.values,
        names=["Retained" if x == 0 else "Churned"
               for x in churn_counts.index],
        title="Customer Churn Distribution",
        hole=0.4
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Dataset Preview")

    st.dataframe(
        df.head(10),
        use_container_width=True
    )


# CHURN ANALYSIS

elif section == "Churn Analysis":

    st.header("Churn Analysis")

    # Geography
    st.subheader("Churn Rate by Geography")

    geo_churn = (
        df.groupby("Geography")["Exited"]
        .mean()
        .mul(100)
        .reset_index()
    )

    fig = px.bar(
        geo_churn,
        x="Geography",
        y="Exited",
        labels={"Exited": "Churn Rate (%)"},
        title="Churn Rate by Geography"
    )

    st.plotly_chart(fig, use_container_width=True)

    # Age
    st.subheader("Churn Rate by Age")

    fig = px.histogram(
        df,
        x="Age",
        color="Exited",
        nbins=20,
        barmode="overlay",
        title="Age Distribution by Churn Status"
    )

    st.plotly_chart(fig, use_container_width=True)

    # Products
    st.subheader("Churn Rate by Number of Products")

    product_churn = (
        df.groupby("NumOfProducts")["Exited"]
        .mean()
        .mul(100)
        .reset_index()
    )

    fig = px.bar(
        product_churn,
        x="NumOfProducts",
        y="Exited",
        labels={"Exited": "Churn Rate (%)"},
        title="Churn Rate by Number of Products"
    )

    st.plotly_chart(fig, use_container_width=True)

    # Activity
    st.subheader("Churn Rate by Active Membership")

    activity_churn = (
        df.groupby("IsActiveMember")["Exited"]
        .mean()
        .mul(100)
        .reset_index()
    )

    activity_churn["Membership"] = activity_churn[
        "IsActiveMember"
    ].map({
        0: "Inactive",
        1: "Active"
    })

    fig = px.bar(
        activity_churn,
        x="Membership",
        y="Exited",
        labels={"Exited": "Churn Rate (%)"},
        title="Churn Rate by Customer Activity"
    )

    st.plotly_chart(fig, use_container_width=True)


# MODEL PERFORMANCE

elif section == "Model Performance":

    st.header("Model Performance")

    st.info(
        "The dashboard uses the trained Gradient Boosting model "
        "saved in the models folder."
    )

    st.subheader("Evaluation Metrics")

    metrics = {
        "Accuracy": 0.8080,
        "Precision": 0.5891,
        "Recall": 0.1867,
        "F1-Score": 0.2836,
        "ROC-AUC": 0.7748
    }

    cols = st.columns(5)

    for i, (name, value) in enumerate(metrics.items()):
        cols[i].metric(name, f"{value:.4f}")

    st.subheader("Metric Visualization")

    metric_df = pd.DataFrame({
        "Metric": list(metrics.keys()),
        "Score": list(metrics.values())
    })

    fig = px.bar(
        metric_df,
        x="Metric",
        y="Score",
        title="Model Evaluation Metrics",
        range_y=[0, 1]
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Confusion Matrix")

    cm = np.array([
        [1540, 53],
        [331, 76]
    ])

    fig, ax = plt.subplots()

    ax.imshow(cm)

    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])

    ax.set_xticklabels(["Retained", "Churned"])
    ax.set_yticklabels(["Retained", "Churned"])

    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                cm[i, j],
                ha="center",
                va="center"
            )

    st.pyplot(fig)


# RISK CALCULATOR

elif section == "Risk Calculator":

    st.header("Customer Churn Risk Calculator")

    st.write(
        "Enter customer information to estimate the probability "
        "of customer churn."
    )

    col1, col2 = st.columns(2)

    with col1:

        credit_score = st.number_input(
            "Credit Score",
            min_value=300,
            max_value=900,
            value=650
        )

        geography = st.selectbox(
            "Geography",
            ["France", "Germany", "Spain"]
        )

        gender = st.selectbox(
            "Gender",
            ["Male", "Female"]
        )

        age = st.number_input(
            "Age",
            min_value=18,
            max_value=100,
            value=40
        )

        tenure = st.number_input(
            "Tenure",
            min_value=0,
            max_value=10,
            value=5
        )

    with col2:

        balance = st.number_input(
            "Balance",
            min_value=0.0,
            value=50000.0
        )

        products = st.number_input(
            "Number of Products",
            min_value=1,
            max_value=4,
            value=2
        )

        credit_card = st.selectbox(
            "Has Credit Card",
            ["Yes", "No"]
        )

        active_member = st.selectbox(
            "Active Member",
            ["Yes", "No"]
        )

        salary = st.number_input(
            "Estimated Salary",
            min_value=0.0,
            value=100000.0
        )

    predict_button = st.button(
        "🔮 Calculate Churn Risk",
        type="primary"
    )

    if predict_button:

        # Create input using the original dataset columns
        input_data = pd.DataFrame({
            "CreditScore": [credit_score],
            "Geography": [geography],
            "Gender": [gender],
            "Age": [age],
            "Tenure": [tenure],
            "Balance": [balance],
            "NumOfProducts": [products],
            "HasCrCard": [
                1 if credit_card == "Yes" else 0
            ],
            "IsActiveMember": [
                1 if active_member == "Yes" else 0
            ],
            "EstimatedSalary": [salary]
        })

        try:

            probability = model.predict_proba(input_data)[0][1]

            prediction = model.predict(input_data)[0]

            probability_percent = probability * 100

            if probability_percent < 30:
                risk = "LOW"
                message = "Low churn risk"

            elif probability_percent < 60:
                risk = "MEDIUM"
                message = "Moderate churn risk"

            else:
                risk = "HIGH"
                message = "High churn risk"

            st.divider()

            st.subheader("Prediction Result")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Churn Probability",
                f"{probability_percent:.2f}%"
            )

            col2.metric(
                "Risk Level",
                risk
            )

            col3.metric(
                "Prediction",
                "Likely to Churn"
                if prediction == 1
                else "Likely to Stay"
            )

            if risk == "HIGH":
                st.error(f"🔴 {message}")

            elif risk == "MEDIUM":
                st.warning(f"🟠 {message}")

            else:
                st.success(f"🟢 {message}")

        except Exception as e:

            st.error(
                "Prediction could not be completed."
            )

            st.exception(e)


# WHAT-IF SIMULATOR

elif section == "What-if Simulator":

    st.header("What-if Churn Simulator")

    st.write(
        "Change customer characteristics and observe how "
        "the estimated churn probability changes."
    )

    col1, col2 = st.columns(2)

    with col1:

        age = st.slider(
            "Age",
            18,
            90,
            45
        )

        balance = st.number_input(
            "Balance",
            min_value=0.0,
            value=100000.0
        )

        products = st.slider(
            "Number of Products",
            1,
            4,
            2
        )

        active = st.selectbox(
            "Active Member",
            ["Yes", "No"]
        )

    with col2:

        geography = st.selectbox(
            "Geography",
            ["France", "Germany", "Spain"]
        )

        gender = st.selectbox(
            "Gender",
            ["Male", "Female"]
        )

        credit_score = st.slider(
            "Credit Score",
            300,
            900,
            650
        )

        salary = st.number_input(
            "Estimated Salary",
            min_value=0.0,
            value=100000.0
        )

    if st.button("Calculate Scenario"):

        scenario = pd.DataFrame({
            "CreditScore": [credit_score],
            "Geography": [geography],
            "Gender": [gender],
            "Age": [age],
            "Tenure": [5],
            "Balance": [balance],
            "NumOfProducts": [products],
            "HasCrCard": [1],
            "IsActiveMember": [
                1 if active == "Yes" else 0
            ],
            "EstimatedSalary": [salary]
        })

        try:

            probability = model.predict_proba(
                scenario
            )[0][1] * 100

            st.subheader("Scenario Result")

            st.metric(
                "Estimated Churn Probability",
                f"{probability:.2f}%"
            )

            if probability < 30:
                st.success("🟢 Low Risk")

            elif probability < 60:
                st.warning("🟠 Medium Risk")

            else:
                st.error("🔴 High Risk")

        except Exception as e:

            st.error(
                "Scenario prediction could not be completed."
            )

            st.exception(e)


# FEATURE IMPORTANCE

elif section == "Feature Importance":

    st.header("Feature Importance")

    try:

        feature_names = [
            "CreditScore",
            "Geography",
            "Gender",
            "Age",
            "Tenure",
            "Balance",
            "NumOfProducts",
            "HasCrCard",
            "IsActiveMember",
            "EstimatedSalary"
        ]

        if hasattr(model, "feature_importances_"):

            importance = model.feature_importances_

            importance_df = pd.DataFrame({
                "Feature": feature_names,
                "Importance": importance
            })

            importance_df = importance_df.sort_values(
                "Importance",
                ascending=False
            )

            fig = px.bar(
                importance_df,
                x="Importance",
                y="Feature",
                orientation="h",
                title="Feature Importance"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.dataframe(
                importance_df,
                use_container_width=True
            )

        else:

            st.warning(
                "Feature importance is not directly available "
                "for this model."
            )

    except Exception as e:

        st.error(
            "Feature importance could not be displayed."
        )

        st.exception(e)


# EXECUTIVE SUMMARY

elif section == "Executive Summary":

    st.header("Executive Summary")

    churn_rate = (
        df["Exited"].mean() * 100
    )

    st.markdown(
        f"""
        ### Key Findings

        - The dataset contains **{len(df):,} customers**.
        - Overall customer churn rate is approximately
          **{churn_rate:.2f}%**.
        - Germany shows a substantially higher churn rate
          compared with France and Spain.
        - Inactive customers have a higher churn rate than
          active customers.
        - Customer age is an important churn-related factor.
        - Customers with certain product combinations show
          significantly higher churn.
        - Balance and customer engagement can provide useful
          signals for churn-risk assessment.

        ### Business Recommendations

        **1. Target high-risk customers**

        Use predicted churn probability to prioritize
        retention campaigns.

        **2. Focus on inactive customers**

        Create engagement campaigns for customers who are
        becoming less active.

        **3. Monitor product usage**

        Investigate customers with unusual numbers of
        products and identify potential service issues.

        **4. Focus on high-risk demographics**

        Develop targeted retention strategies for customer
        groups with historically higher churn.

        **5. Use risk scoring for proactive retention**

        Instead of waiting until customers leave, use the
        model's probability score to identify customers
        who may churn.
        """
    )

    st.success(
        "The dashboard combines customer analytics, "
        "machine learning prediction, risk scoring, "
        "and business insights in one application."
    )


# FOOTER

st.divider()

st.caption(
    "Bank Customer Churn Risk Dashboard | "
    "Predictive Modeling and Risk Scoring"
)