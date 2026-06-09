import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Smart Sales Forecasting",
    layout="wide"
)

st.title("📈 Smart Sales Forecasting System")

model = joblib.load("models/best_model.pkl")

st.sidebar.header("Input Features")

store = st.number_input("Store", 1, 45, 1)
dept = st.number_input("Department", 1, 99, 1)
temperature = st.number_input("Temperature", value=70.0)
fuel_price = st.number_input("Fuel Price", value=3.0)
cpi = st.number_input("CPI", value=220.0)
unemployment = st.number_input("Unemployment", value=8.0)
size = st.number_input("Store Size", value=150000)

month = st.slider("Month", 1, 12, 6)
week = st.slider("Week", 1, 52, 25)
year = st.slider("Year", 2010, 2013, 2012)

lag_1 = st.number_input("Last Week Sales", value=20000.0)
lag_4 = st.number_input("Sales 4 Weeks Ago", value=18000.0)
lag_12 = st.number_input("Sales 12 Weeks Ago", value=15000.0)

rolling_4 = st.number_input("Rolling Avg 4 Weeks", value=19000.0)
rolling_12 = st.number_input("Rolling Avg 12 Weeks", value=17000.0)

if st.button("Predict Sales"):

    input_df = pd.DataFrame([{
        "Store": store,
        "Dept": dept,
        "IsHoliday": 0,
        "Temperature": temperature,
        "Fuel_Price": fuel_price,
        "MarkDown1": 0,
        "MarkDown2": 0,
        "MarkDown3": 0,
        "MarkDown4": 0,
        "MarkDown5": 0,
        "CPI": cpi,
        "Unemployment": unemployment,
        "Type": 0,
        "Size": size,
        "Year": year,
        "Month": month,
        "Week": week,
        "Quarter": (month - 1)//3 + 1,
        "DayOfYear": month * 30,
        "Lag_1": lag_1,
        "Lag_4": lag_4,
        "Lag_12": lag_12,
        "Rolling_4": rolling_4,
        "Rolling_12": rolling_12,
        "Store_Avg_Sales": rolling_12,
        "Dept_Avg_Sales": rolling_12
    }])

    prediction = model.predict(input_df)[0]

    st.success(
        f"Predicted Weekly Sales: ${prediction:,.2f}"
    )