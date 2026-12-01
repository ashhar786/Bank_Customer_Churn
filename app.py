import streamlit as st
import pandas as pd
import joblib


# --------------------------------------------------
# Load trained model
# --------------------------------------------------

model = joblib.load(
    "models/gradient_boosting_churn_model.pkl"
)


# --------------------------------------------------
# Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Bank Customer Churn Risk",
    page_icon="",
    layout="wide"
)


# --------------------------------------------------
# Title
# --------------------------------------------------

st.title(" Bank Customer Churn Risk Predictor")

st.write(
    "Enter customer details to estimate the probability "
    "of customer churn."
)

st.divider()


# --------------------------------------------------
# Customer Information
# --------------------------------------------------

st.subheader(" Customer Information")

col1, col2, col3 = st.columns(3)

with col1:
    credit_score = st.number_input(
        "Credit Score",
        min_value=300,
        max_value=900,
        value=650
    )

    age = st.number_input(
        "Age",
        min_value=18,
        max_value=100,
        value=40
    )

    geography = st.selectbox(
        "Geography",
        ["France", "Germany", "Spain"]
    )


with col2:
    gender = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

    tenure = st.number_input(
        "Tenure",
        min_value=0,
        max_value=10,
        value=5
    )

    balance = st.number_input(
        "Balance",
        min_value=0.0,
        value=100000.0
    )


with col3:
    num_of_products = st.number_input(
        "Number of Products",
        min_value=1,
        max_value=4,
        value=2
    )

    has_cr_card = st.selectbox(
        "Has Credit Card",
        [0, 1]
    )

    is_active_member = st.selectbox(
        "Active Member",
        [0, 1]
    )


estimated_salary = st.number_input(
    "Estimated Salary",
    min_value=0.0,
    value=80000.0
)


st.divider()


# --------------------------------------------------
# Prediction
# --------------------------------------------------

if st.button(
    " Predict Churn Risk",
    use_container_width=True
):

    customer_data = pd.DataFrame([{
        "CreditScore": credit_score,
        "Geography": geography,
        "Gender": gender,
        "Age": age,
        "Tenure": tenure,
        "Balance": balance,
        "NumOfProducts": num_of_products,
        "HasCrCard": has_cr_card,
        "IsActiveMember": is_active_member,
        "EstimatedSalary": estimated_salary
    }])

    # Predict churn probability
    probability = model.predict_proba(
        customer_data
    )[0][1]

    risk_percentage = probability * 100


    # --------------------------------------------------
    # Risk classification
    # --------------------------------------------------

    if probability < 0.30:
        risk_level = "Low"

    elif probability < 0.60:
        risk_level = "Medium"

    else:
        risk_level = "High"


    # --------------------------------------------------
    # Display result
    # --------------------------------------------------

    st.subheader(" Prediction Result")

    result_col1, result_col2 = st.columns(2)

    with result_col1:

        st.metric(
            "Churn Probability",
            f"{risk_percentage:.2f}%"
        )

    with result_col2:

        st.metric(
            "Risk Level",
            risk_level
        )


    # --------------------------------------------------
    # Probability bar
    # --------------------------------------------------

    st.write("### Churn Probability")

    st.progress(
        probability
    )


    # --------------------------------------------------
    # Recommendation
    # --------------------------------------------------

    if risk_level == "Low":

        st.success(
            " Low churn risk. "
            "The customer is currently less likely to leave."
        )

        st.info(
            "Recommendation: Continue regular customer engagement."
        )

    elif risk_level == "Medium":

        st.warning(
            " Medium churn risk. "
            "The customer may require additional attention."
        )

        st.info(
            "Recommendation: Consider targeted engagement "
            "and retention offers."
        )

    else:

        st.error(
            " High churn risk. "
            "The customer has a high predicted probability of leaving."
        )

        st.info(
            "Recommendation: Prioritize this customer for "
            "retention and personalized support."
        )