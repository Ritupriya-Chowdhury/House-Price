import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="House Price Predictor", page_icon="🏠")

@st.cache_resource
def load_model():
    return joblib.load("house_price_model.pkl")

model = load_model()

st.title("🏠 House Price Predictor")
st.write("Enter the house and area details to estimate the price.")

col1, col2 = st.columns(2)
with col1:
    income = st.number_input("Avg. Area Income", 30000.0, 120000.0, 70000.0, step=500.0)
    age = st.number_input("House Age (years)", 1.0, 10.0, 6.0, step=0.1)
    population = st.number_input("Area Population", 5000, 70000, 35000, step=500)
with col2:
    rooms = st.number_input("Number of Rooms", 2, 11, 7)
    bedrooms = st.number_input("Number of Bedrooms", 1, 7, 4)

if st.button("Predict Price", type="primary"):
    if bedrooms > rooms:
        st.error("Bedrooms cannot be more than total rooms.")
    else:
        X_new = pd.DataFrame([{
            "Avg. Area Income": income,
            "House Age": age,
            "Number of Rooms": rooms,
            "Number of Bedrooms": bedrooms,
            "Area Population": population,
        }])
        price = model.predict(X_new)[0]
        st.success(f"Estimated Price: ${price:,.0f}")
        st.caption("Typical error is about ±$85,000 (test MAE).")