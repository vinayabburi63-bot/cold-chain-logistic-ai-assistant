import pandas as pd
from sqlalchemy import create_engine
from sqlalchemy.types import VARCHAR

CSV_PATH = r"data\raw\dynamic_supply_chain_logistics_dataset.csv"

# The @ in the password is written as %40 so the URL works
engine = create_engine(
    "mssql+pymssql://sa:YourStrong%40Passw0rd@localhost:1433/ColdChain"
)

df = pd.read_csv(CSV_PATH, parse_dates=["timestamp"])

# "timestamp" is also a SQL Server data type name, so rename it to be safe
df = df.rename(columns={"timestamp": "event_time"})

print("Rows read from CSV:", len(df))

df.to_sql(
    "supply_chain",
    engine,
    schema="dbo",
    if_exists="replace",
    index=False,
    chunksize=500,
    dtype={"risk_classification": VARCHAR(30)},
)

print("Done. Loaded into ColdChain.dbo.supply_chain")