# scripts/csv_to_sqlite.py
import sqlite3, pandas as pd
from pathlib import Path
df = pd.read_csv(Path("data/processed") / "processed_creditcard.csv")
con = sqlite3.connect("data/db.sqlite")
df.to_sql("transactions", con, if_exists="replace", index=False)
print("Wrote to data/db.sqlite (table: transactions)")
