import os
import pandas as pd
from sqlalchemy import create_engine

engine = create_engine(os.environ["DATABASE_URL"])
fares = pd.read_sql("SELECT * FROM fares", engine)
traffic = pd.read_sql("SELECT * FROM traffic", engine)

lines = [f"Fare rows: {len(fares)}",
         f"Missing values: {fares.isna().sum().sum()}",
         f"Duplicate rows: {fares.duplicated().sum()}",
         f"Price range: {fares['price'].min()} to {fares['price'].max()}"]

g = fares.groupby(["route", "class"])["price"]
q1, q3 = g.transform("quantile", 0.25), g.transform("quantile", 0.75)
high = fares["price"] > q3 + 1.5 * (q3 - q1)
lines.append(f"Unusually high fares (kept): {high.sum()}")

all_months = pd.date_range(traffic["month"].min(),
                           traffic["month"].max(), freq="MS")
for pair, t in traffic.groupby("pair"):
    lines.append(f"{pair}: {len(all_months.difference(t['month']))} missing months")

os.makedirs("reports", exist_ok=True)
with open("reports/data_quality.txt", "w") as f:
    f.write("\n".join(lines))
print("\n".join(lines))