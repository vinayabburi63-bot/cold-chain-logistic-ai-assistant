
import pandas as pd

df = pd.read_csv(
    "data/raw/dynamic_supply_chain_logistics_dataset.csv"
)

excluded = [
    "timestamp",
    "risk_classification"
]

features = df.drop(columns=excluded)

corr = features.corr()

# Find the strongest feature relationships
pairs = (
    corr.where(
        ~pd.DataFrame(
            __import__("numpy").eye(len(corr)),
            index=corr.index,
            columns=corr.columns
        ).astype(bool)
    )
    .stack()
    .reset_index()
)

pairs.columns = ["Feature 1", "Feature 2", "Correlation"]

pairs["Absolute Correlation"] = pairs["Correlation"].abs()

pairs = pairs.sort_values(
    "Absolute Correlation",
    ascending=False
)

print("\n===== TOP 20 FEATURE RELATIONSHIPS =====")
print(pairs.head(20).to_string(index=False))

print("\n===== ANALYSIS COMPLETE =====")
