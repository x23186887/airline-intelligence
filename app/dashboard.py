import math
import os
import pandas as pd
import streamlit as st
from sqlalchemy import create_engine, text

engine = create_engine(os.environ["DATABASE_URL"])
st.title("Airline Commercial Intelligence")

routes = pd.read_sql("SELECT DISTINCT route FROM fares ORDER BY route", engine)
route = st.selectbox("Route", routes["route"])
cabin = st.selectbox("Class", ["Economy", "Business"])

query = text('SELECT airline, days_left, price FROM fares '
             'WHERE route = :route AND "class" = :cabin')
df = pd.read_sql(query, engine, params={"route": route, "cabin": cabin})

st.subheader("Average listed fare by days before departure")
st.line_chart(df.groupby("days_left")["price"].mean())

st.subheader("Average listed fare by airline")
st.bar_chart(df.groupby("airline")["price"].mean())

st.subheader("Break-even check")
current = st.number_input("Current fare (₹)", min_value=1, value=10000)
bookings = st.number_input("Current bookings (assumed)", min_value=1, value=100)
proposed = st.number_input("Proposed fare (₹)", min_value=1, value=10500)
needed = math.ceil(current * bookings / proposed)
st.metric("Bookings needed to match current revenue", needed)