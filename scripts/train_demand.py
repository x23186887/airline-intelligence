import os
import sys
import joblib
import pandas as pd
from sqlalchemy import create_engine
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import mean_absolute_error

sys.path.append("app")
from pricing import features

df = pd.read_sql("SELECT * FROM synthetic_bookings WHERE seats_before > 20",
                 create_engine(os.environ["DATABASE_URL"]))
train = df[df["departure_date"] < "2022-10-01"]
test = df[df["departure_date"] >= "2022-10-01"]

def X(d):
    return features(d["days_left"], d["price_ratio"].values,
                    d["is_weekend"].values, d["is_holiday"].values)

model = PoissonRegressor(alpha=0, max_iter=1000).fit(X(train), train["bookings"])
base = test["days_left"].map(train.groupby("days_left")["bookings"].mean())
print("Baseline MAE:", round(mean_absolute_error(test["bookings"], base), 3))
print("Demand MAE:", round(mean_absolute_error(test["bookings"], model.predict(X(test))), 3))

os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/demand_model.joblib")