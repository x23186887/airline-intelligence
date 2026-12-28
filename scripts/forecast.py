import os
import mlflow
import pandas as pd
from sqlalchemy import create_engine
from sklearn.ensemble import HistGradientBoostingRegressor

engine = create_engine(os.environ["DATABASE_URL"])
t = pd.read_sql("SELECT * FROM traffic", engine)

last = t["month"].max()
next_month = last + pd.offsets.MonthBegin(1)
months = pd.date_range(t["month"].min(), next_month, freq="MS")

# One row per route per month; missing months stay empty
frames = []
for code, (pair, g) in enumerate(t.groupby("pair")):
    s = g.set_index("month")["passengers"].reindex(months)
    f = pd.DataFrame({"pair": pair, "code": code, "month": months, "y": s.values})
    for lag in [1, 2, 3, 12]:
        f[f"lag{lag}"] = s.shift(lag).values
    frames.append(f)
data = pd.concat(frames, ignore_index=True)
data["moy"] = data["month"].dt.month

X = ["code", "moy", "lag1", "lag2", "lag3", "lag12"]
covid = data["month"].between("2020-03-01", "2022-03-01")

def fit(train):
    train = train[train["y"].notna()]
    model = HistGradientBoostingRegressor(loss="absolute_error", random_state=42)
    return model.fit(train[X], train["y"])

def evaluate(name, start, end):
    test = data[data["month"].between(start, end)].dropna(subset=["y", "lag1", "lag12"])
    preds = {
        "same_month_last_year": test["lag12"],
        "last_month": test["lag1"],
        "gradient_boosting": fit(data[(data["month"] < start) & ~covid]).predict(test[X]),
    }
    scores = {}
    for model_name, p in preds.items():
        error = (test["y"] - p).abs()
        with mlflow.start_run(run_name=f"{model_name}_{name}"):
            mlflow.log_params({"model": model_name, "period": name})
            mlflow.log_metrics({"mae": error.mean(),
                                "wape": error.sum() / test["y"].sum()})
        scores[model_name] = error.mean()
        print(f"{name:10} {model_name:22} MAE {error.mean():,.0f}  "
              f"WAPE {error.sum() / test['y'].sum():.1%}")
    return scores

mlflow.set_experiment("traffic_forecast")
year = pd.DateOffset(months=12)
month = pd.DateOffset(months=1)

# Choose on one year, then report on the following, unseen year
val = evaluate("validation", last - 2 * year + month, last - year)
best = min(val, key=val.get)
evaluate("test", last - year + month, last)
print("Chosen on validation:", best)

future = data[data["month"] == next_month].copy()
if best == "gradient_boosting":
    future["forecast"] = fit(data[~covid]).predict(future[X])
else:
    column = "lag12" if best == "same_month_last_year" else "lag1"
    future["forecast"] = future[column]
future[["pair", "month", "forecast"]].to_sql(
    "forecasts", engine, if_exists="replace", index=False)