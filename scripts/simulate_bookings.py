import os
import numpy as np
import pandas as pd
from sqlalchemy import create_engine
from sklearn.linear_model import PoissonRegressor

engine = create_engine(os.environ["DATABASE_URL"])
fares = pd.read_sql("""SELECT route, days_left, AVG(price) AS base_fare
    FROM fares WHERE "class" = 'Economy'
    GROUP BY route, days_left""", engine)

rng = np.random.default_rng(42)
TRUE_ELASTICITY = -1.2
holidays = {(1, 26), (8, 15), (10, 2)}  # fixed national holidays only

rows = []
for route, g in fares.groupby("route"):
    g = g.sort_values("days_left", ascending=False)
    for date in pd.date_range("2022-01-01", "2022-12-31"):
        seats = 180
        weekend = int(date.dayofweek >= 4)  # Friday to Sunday
        holiday = int((date.month, date.day) in holidays)
        for days, base in zip(g["days_left"], g["base_fare"]):
            ratio = rng.uniform(0.8, 1.2)
            expected = ((1 + 5 * np.exp(-days / 10)) * ratio ** TRUE_ELASTICITY
                        * (1 + 0.15 * weekend) * (1 + 0.3 * holiday))
            booked = min(rng.poisson(expected), seats)
            rows.append((route, date, days, round(base * ratio), ratio,
                         weekend, holiday, seats, booked))
            seats -= booked

df = pd.DataFrame(rows, columns=["route", "departure_date", "days_left",
    "fare", "price_ratio", "is_weekend", "is_holiday",
    "seats_before", "bookings"])
df["data_source"] = "synthetic"
df.to_sql("synthetic_bookings", engine, if_exists="replace",
          index=False, chunksize=10000)

# Check: can a model recover the sensitivity we put in?
open_rows = df[df["seats_before"] > 20]
X = pd.get_dummies(open_rows["days_left"], prefix="d", dtype=float)
X["log_ratio"] = np.log(open_rows["price_ratio"])
X["weekend"] = open_rows["is_weekend"]
X["holiday"] = open_rows["is_holiday"]
model = PoissonRegressor(alpha=0, max_iter=1000).fit(X, open_rows["bookings"])
found = model.coef_[list(X.columns).index("log_ratio")]
print(f"Rows: {len(df)}  True: {TRUE_ELASTICITY}  Recovered: {found:.2f}")