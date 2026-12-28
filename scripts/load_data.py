import os
import pandas as pd
from sqlalchemy import create_engine

engine = create_engine(os.environ["DATABASE_URL"])

df = pd.read_csv("data/raw/Clean_Dataset.csv")
df = df.drop(columns=["Unnamed: 0"], errors="ignore")
df = df.drop_duplicates()
df["route"] = df["source_city"] + "-" + df["destination_city"]

df.to_sql("fares", engine, if_exists="replace", index=False, chunksize=10000)
print(f"Loaded {len(df)} rows")