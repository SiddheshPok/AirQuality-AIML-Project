# app.py
import streamlit as st
import numpy as np
import pandas as pd
import pickle
from tensorflow.keras.models import load_model
import plotly.express as px
import os

st.set_page_config(page_title="AirQuality AI", layout="wide", initial_sidebar_state="expanded")

# -----------------------
# Load artifacts
# -----------------------
missing = []
if not os.path.exists("air_quality_model.keras"):
    missing.append("air_quality_model.keras")
if not os.path.exists("scaler.pkl"):
    missing.append("scaler.pkl")
if not os.path.exists("state_encoder.pkl"):
    missing.append("state_encoder.pkl")
if not os.path.exists("area_encoder.pkl"):
    missing.append("area_encoder.pkl")
if not os.path.exists("feature_cols.pkl"):
    missing.append("feature_cols.pkl")
if not os.path.exists("health_model.pkl"):
    missing.append("health_model.pkl")
if not os.path.exists("health_scaler.pkl"):
    missing.append("health_scaler.pkl")

if missing:
    st.error("Missing files: " + ", ".join(missing) + "\n\nRun training scripts (train_aqi.py and train_health.py) first.")
    st.stop()

# load
model = load_model("air_quality_model.keras")
with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)
with open("state_encoder.pkl", "rb") as f:
    state_enc = pickle.load(f)
with open("area_encoder.pkl", "rb") as f:
    area_enc = pickle.load(f)
with open("feature_cols.pkl", "rb") as f:
    feature_cols = pickle.load(f)

with open("health_model.pkl", "rb") as f:
    health_model = pickle.load(f)
with open("health_scaler.pkl", "rb") as f:
    health_scaler = pickle.load(f)
with open("health_feature_cols.pkl", "rb") as f:
    health_feature_cols = pickle.load(f)

# -----------------------
# UI
# -----------------------
st.markdown("<style>body{background:linear-gradient(180deg,#f7fbff,#ffffff);}</style>", unsafe_allow_html=True)
st.markdown("<h1 style='text-align:center;color:#0A84FF;'>🌫 AirQuality AI — Pro UI</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center;color:#666;'>AQI prediction (ANN) + Health Risk (Logistic Regression)</p>", unsafe_allow_html=True)
st.markdown("---")

left, right = st.columns([1, 1])

with left:
    st.subheader("🔹 Input Parameters")
    SO2 = st.number_input("SO₂ (µg/m³)", 0.0, 500.0, 25.0)
    NO2 = st.number_input("NO₂ (µg/m³)", 0.0, 500.0, 40.0)
    SPM = st.number_input("SPM (µg/m³)", 0.0, 1000.0, 180.0)
    STATE = st.selectbox("State", list(state_enc.classes_))
    AREA = st.selectbox("Area Type", list(area_enc.classes_))
    YEAR = st.number_input("Year", 1995, 2035, 2025)
    MONTH = st.slider("Month", 1, 12, 6)
    if st.button("🔍 Predict"):
        # prepare features exactly in the same order as feature_cols
        s = int(state_enc.transform([STATE])[0])
        a = int(area_enc.transform([AREA])[0])
        input_row = pd.DataFrame([[SO2, NO2, SPM, s, a, int(YEAR), int(MONTH)]], columns=feature_cols)
        # scale using saved scaler
        X_scaled = scaler.transform(input_row)
        # predict
        pred_aqi = float(model.predict(X_scaled)[0][0])

        # health model prediction (use same encoded features)
        health_input = pd.DataFrame([[SO2, NO2, SPM, s, a, int(YEAR), int(MONTH)]], columns=health_feature_cols)
        health_scaled = health_scaler.transform(health_input)
        health_prob = health_model.predict_proba(health_scaled)[0][1]
        health_pred = int(health_prob >= 0.5)

        # AQI Interpretation
        def interpret(aqi):
            if aqi <= 50:
                return "Good 😊 (0–50)", "🟢 Air quality is clean & poses little or no risk.", "#2ECC71"
            elif aqi <= 100:
                return "Satisfactory 🙂 (51–100)", "🟡 Acceptable; minor discomfort possible for very sensitive people.", "#F1C40F"
            elif aqi <= 200:
                return "Moderate 😐 (101–200)", "🟠 Moderate pollution; discomfort for sensitive groups.", "#E67E22"
            elif aqi <= 300:
                return "Poor 😷 (201–300)", "🔴 Breathing discomfort on prolonged exposure.", "#E74C3C"
            elif aqi <= 400:
                return "Very Poor 🤒 (301–400)", "🟣 Respiratory illness possible on long exposure.", "#8E44AD"
            else:
                return "Severe 💀 (401–500)", "⚫ Very unhealthy. Serious risk even for healthy people.", "#2C3E50"

        category_text, health_msg, color = interpret(pred_aqi)

        # Right side output cards & charts
        with right:
            st.markdown(f"""
            <div style="background:{color}; padding:20px; border-radius:12px; color:white; text-align:center;">
                <h2 style="margin:6px">Predicted AQI: {pred_aqi:.2f}</h2>
                <h4 style="margin:6px">{category_text}</h4>
            </div>""", unsafe_allow_html=True)

            st.markdown("### 🩺 Health Risk Score")
            risk_text = "High Risk" if health_pred==1 else "Low Risk"
            risk_color = "#E74C3C" if health_pred==1 else "#2ECC71"
            st.markdown(f"<div style='padding:12px;border-radius:10px;background:{risk_color};color:white;text-align:center'><b>{risk_text}</b> — Probability: {health_prob:.2f}</div>", unsafe_allow_html=True)

            st.markdown("### 📊 Pollutant Breakdown")
            donut_df = pd.DataFrame({
                "Pollutant": ["SO2", "NO2", "SPM"],
                "Value": [SO2, NO2, SPM]
            })
            fig = px.pie(donut_df, names="Pollutant", values="Value", hole=0.5, title="Pollutant Contribution")
            st.plotly_chart(fig, width=600, use_container_width="stretch")

            line_df = pd.DataFrame({
                "Pollutant": ["SO2", "NO2", "SPM"],
                "Level": [SO2, NO2, SPM]
            })
            fig2 = px.line(line_df, x="Pollutant", y="Level", markers=True, title="Pollutant Levels")
            st.plotly_chart(fig2, width=600, use_container_width="stretch")

            st.markdown("### ℹ️ Health Message")
            st.info(health_msg)

# Footer
st.markdown("---")
st.caption("Developed by Siddhesh Pokharkar | AIML Capstone Project | © 2025")
