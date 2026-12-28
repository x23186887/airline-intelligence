import os
import joblib
import pandas as pd
import streamlit as st
from sqlalchemy import create_engine
from pricing import best_price

df = pd.read_sql("""SELECT * FROM fares WHERE "class" = 'Economy'""",
                 create_engine(os.environ["DATABASE_URL"]))
fare_model = joblib.load("models/fare_model.joblib")
demand_model = joblib.load("models/demand_model.joblib")

st.title("Booking Demand Pricing")
st.warning("Demand comes from synthetic bookings. Not real passenger behaviour.")
for col in ["route", "airline"]:
    df = df[df[col] == st.selectbox(col.title(), sorted(df[col].unique()))]

days = st.slider("Days before departure", 1, 49, 15)
seats = st.number_input("Seats left", 1, 180, 50)
weekend = st.checkbox("Friday to Sunday departure")
holiday = st.checkbox("National holiday departure")

flights = df.drop_duplicates("flight").assign(days_left=days)
market = float(pd.Series(fare_model.predict(
    flights[fare_model.feature_names_in_])).median())
price, sold, revenue = best_price(demand_model, market, days, seats,
                                  int(weekend), int(holiday))

st.metric("Predicted market fare", f"₹{market:,.0f}")
st.metric("Suggested fare", f"₹{price:,.0f}")
st.metric("Expected bookings until departure", f"{sold:.0f}")
st.metric("Expected revenue", f"₹{revenue:,.0f}")