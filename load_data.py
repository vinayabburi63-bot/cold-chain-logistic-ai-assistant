import os
from pathlib import Path

import pandas as pd
from sqlalchemy.types import VARCHAR

from backend.data_validation import validate_shipment_dataset
from backend.database import engine, ensure_database_exists


PROJECT_ROOT = Path(__file__).resolve().parent
CSV_PATH = Path(os.getenv(
    "CSV_PATH",
    os.getenv(
        "SHIPMENT_DATASET_PATH",
        str(PROJECT_ROOT / "data" / "raw" / "dynamic_supply_chain_logistics_dataset.csv"),
    ),
)).expanduser()

df = validate_shipment_dataset(pd.read_csv(CSV_PATH))
df = df.rename(columns={"timestamp": "event_time"})

print("Rows read from CSV:", len(df))

ensure_database_exists()

with engine.begin() as connection:
    df.to_sql(
        "supply_chain",
        connection,
        schema="dbo",
        if_exists="replace",
        index=False,
        chunksize=500,
        dtype={"risk_classification": VARCHAR(30)},
    )

print("Done. Loaded into ColdChain.dbo.supply_chain")