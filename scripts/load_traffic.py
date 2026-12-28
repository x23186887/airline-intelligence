import os
import pandas as pd
from sqlalchemy import create_engine

df = pd.read_csv("data/raw/city.csv")

# Make city names match the fare data
names = {"BENGALURU": "BANGALORE",
         "MUMBAI (MUMBAI)": "MUMBAI",
         "MUMBAI (NAVI MUMBAI)": "MUMBAI"}
for col in ["City1", "City2"]:
    df[col] = df[col].str.strip().replace(names)

cities = ["DELHI", "MUMBAI", "BANGALORE", "KOLKATA", "HYDERABAD", "CHENNAI"]
df = df[df["City1"].isin(cities) & df["City2"].isin(cities)
        & (df["City1"] != df["City2"])].copy()

# One two-way route name, e.g. Bangalore-Delhi
df["pair"] = ["-".join(sorted([a.title(), b.title()]))
              for a, b in zip(df["City1"], df["City2"])]
df["passengers"] = df["PaxToCity2"] + df["PaxFromCity2"]
df["month"] = pd.to_datetime(
    df["Year"].astype(str) + "-" + df["Month"].astype(str) + "-01")

out = df.groupby(["pair", "month"], as_index=False)["passengers"].sum()
out.to_sql("traffic", create_engine(os.environ["DATABASE_URL"]),
           if_exists="replace", index=False)
print(f"Loaded {len(out)} rows, {out['pair'].nunique()} routes")