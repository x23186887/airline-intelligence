import os
import joblib
import pandas as pd
from sqlalchemy import create_engine
from sklearn.compose import make_column_transformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OrdinalEncoder

df = pd.read_sql("SELECT * FROM fares", create_engine(os.environ["DATABASE_URL"]))
cats = ["airline", "source_city", "destination_city", "class",
        "stops", "departure_time", "arrival_time"]
features = cats + ["duration", "days_left"]

# Keep each flight entirely in train or test, to reduce leakage
split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_i, test_i = next(split.split(df, groups=df["flight"]))
train, test = df.iloc[train_i], df.iloc[test_i]

# Baseline: median fare for the same route, class and days left
keys = ["route", "class", "days_left"]
medians = train.groupby(keys)["price"].median().rename("base").reset_index()
base = test.merge(medians, on=keys, how="left")["base"].fillna(train["price"].median())
print("Baseline MAE:", round(mean_absolute_error(test["price"], base)))

model = make_pipeline(
    make_column_transformer((OrdinalEncoder(), cats), remainder="passthrough"),
    HistGradientBoostingRegressor(loss="absolute_error", max_iter=300, random_state=42),
)
model.fit(train[features], train["price"])
print("Model MAE:", round(mean_absolute_error(test["price"], model.predict(test[features]))))

os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/fare_model.joblib")