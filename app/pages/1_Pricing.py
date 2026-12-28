import os
import joblib
import pandas as pd
import streamlit as st
from sqlalchemy import create_engine
from pricing import optimise

df = pd.read_sql("SELECT * FROM fares", create_engine(os.environ["DATABASE_URL"]))
model = joblib.load("models/fare_model.joblib")

st.title("Dynamic Pricing")
for col in ["route", "class", "airline"]:
    df = df[df[col] == st.selectbox(col.title(), sorted(df[col].unique()))]

days = st.slider("Days before departure", 1, 49, 15)
seats = st.number_input("Seats left", 1, 300, 80)
bookings = st.number_input("Expected bookings at market fare (assumed)", 1, 300, 100)
elasticity = st.slider("Price elasticity (assumed)", -3.0, -0.1, -0.8)

flights = df.drop_duplicates("flight").assign(days_left=days)
market = float(pd.Series(model.predict(flights[model.feature_names_in_])).median())
price, sold, revenue = optimise(market, bookings, elasticity, seats,
                                market * 0.8, market * 1.2)

st.metric("Predicted market fare", f"₹{market:,.0f}")
st.metric("Suggested fare", f"₹{price:,.0f}")
st.metric("Estimated revenue", f"₹{revenue:,.0f}")
st.caption(f"About {sold:.0f} bookings. Scenario only; limited to ±20% of market fare.")