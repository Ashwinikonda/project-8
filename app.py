import streamlit as st
import pandas as pd
import numpy as np
import pickle

# Load model
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
columns = pickle.load(open("columns.pkl", "rb"))

st.title("💼 HR Attrition Prediction App")

st.write("Enter employee details:")

# Example Inputs (you can expand later)
age = st.slider("Age", 18, 60, 30)
monthly_income = st.number_input("Monthly Income", 1000, 20000, 5000)
job_satisfaction = st.slider("Job Satisfaction (1-4)", 1, 4, 2)
work_life_balance = st.slider("Work Life Balance (1-4)", 1, 4, 2)
overtime = st.selectbox("OverTime", ["Yes", "No"])

# Convert input to dataframe
input_dict = {
    "Age": age,
    "MonthlyIncome": monthly_income,
    "JobSatisfaction": job_satisfaction,
    "WorkLifeBalance": work_life_balance,
    "OverTime_Yes": 1 if overtime == "Yes" else 0
}

input_df = pd.DataFrame([input_dict])

# Match training columns
for col in columns:
    if col not in input_df.columns:
        input_df[col] = 0

input_df = input_df[columns]

# Scale
input_scaled = scaler.transform(input_df)

# Predict
if st.button("Predict"):
    prediction = model.predict(input_scaled)[0]

    if prediction == 1:
        st.error("⚠️ Employee likely to leave")
    else:
        st.success("✅ Employee likely to stay")