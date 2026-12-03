from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Kenya Maize Price Predictor",
    page_icon="🌽",
    layout="wide"
)

# ==========================================
# LOAD MODEL
# ==========================================

import os
import joblib

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "linear_regression.joblib"
)

model = joblib.load(MODEL_PATH)

# ==========================================
# APPLICATION HEADER
# ==========================================

st.title("🌽 Kenya Maize Price Predictor")

st.write(
    "A machine learning application for predicting "
    "monthly maize prices across selected Kenyan markets."
)

st.divider()

# ==========================================
# MODEL PERFORMANCE
# ==========================================

st.subheader("Model Performance")

col1, col2, col3 = st.columns(3)

col1.metric("Test MAE", "2.715 KES/kg")
col2.metric("Test RMSE", "3.897 KES/kg")
col3.metric("Test R²", "0.922")

st.caption(
    "Linear Regression results on the held-out test dataset."
)

st.divider()

# ==========================================
# PREDICTION INPUTS
# ==========================================

st.subheader("Enter Prediction Details")

markets = [
    "Garissa", "Hola", "Kajiado", "Kilifi",
    "Kitui", "Lodwar", "Mandera", "Marigat",
    "Marsabit"
]

col1, col2 = st.columns(2)

with col1:
    market = st.selectbox("Select Market", markets)

    year = st.number_input(
        "Prediction Year",
        min_value=2006,
        max_value=2030,
        value=2021,
        step=1
    )

with col2:
    month = st.selectbox(
        "Prediction Month",
        options=list(range(1, 13)),
        format_func=lambda x: pd.Timestamp(
            year=2020, month=x, day=1
        ).strftime("%B")
    )

    lag_1 = st.number_input(
        "Previous Month's Price (KES/kg)",
        min_value=0.0,
        value=50.0,
        step=0.5
    )

# ==========================================
# PREDICTION
# ==========================================

if st.button("Predict Maize Price", type="primary"):

    input_data = pd.DataFrame([{
        "market": market,
        "year": year,
        "month": month,
        "lag_1": lag_1
    }])

    # Linear Regression prediction
    prediction = model.predict(input_data)[0]

    # Naive Persistence benchmark
    naive_prediction = lag_1

    st.divider()
    st.subheader("Prediction Results")

    col1, col2 = st.columns(2)

    col1.metric(
        "Linear Regression",
        f"KES {prediction:.2f}/kg"
    )

    col2.metric(
        "Naive Persistence",
        f"KES {naive_prediction:.2f}/kg"
    )

    st.info(
        "Naive Persistence assumes that the next month's "
        "price remains equal to the previous month's price."
    )

    st.caption(
        "Predictions are estimates based on historical data "
        "and are not guaranteed market prices."
    )
