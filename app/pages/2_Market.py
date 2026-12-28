import os
import pandas as pd
import streamlit as st
from sqlalchemy import create_engine

engine = create_engine(os.environ["DATABASE_URL"])
traffic = pd.read_sql("SELECT * FROM traffic", engine)
fares = pd.read_sql('SELECT route, airline, "class", days_left, price FROM fares', engine)

st.title("Market Overview")
pair = st.selectbox("Route (both directions)", sorted(traffic["pair"].unique()))
st.subheader("Monthly passengers")
st.line_chart(traffic[traffic["pair"] == pair].set_index("month")["passengers"])

cabin = st.selectbox("Class", ["Economy", "Business"])
f = fares[fares["class"] == cabin]
st.subheader("Average fare by route (₹)")
st.bar_chart(f.groupby("route")["price"].mean())
st.subheader("Average fare: airline by days before departure")
f = f.assign(window=pd.cut(f["days_left"], [0, 3, 7, 14, 30, 50],
             labels=["1-3", "4-7", "8-14", "15-30", "31+"]))
st.dataframe(f.pivot_table(index="airline", columns="window",
             values="price", aggfunc="mean", observed=False).round(0))

fc = pd.read_sql("SELECT * FROM forecasts", engine)
row = fc[fc["pair"] == pair].iloc[0]
st.metric(f"Forecast for {row['month']:%B %Y}", f"{row['forecast']:,.0f} passengers")