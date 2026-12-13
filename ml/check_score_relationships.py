
import pandas as pd

df = pd.read_csv(
    "data/raw/dynamic_supply_chain_logistics_dataset.csv"
)

target = "disruption_likelihood_score"

excluded = [
    "timestamp",
    "risk_classification",
    "disruption_likelihood_score",
    "delay_probability",
    "delivery_time_deviation",
    "eta_variation_hours"
]

features = df.drop(columns=excluded)

correlations = (
    features
    .corrwith(df[target])
    .sort_values(key=abs, ascending=False)
)

print("\n===== CORRELATION WITH DISRUPTION SCORE =====")
print(correlations.round(4))

print("\n===== TOP 5 FEATURES =====")
print(correlations.head(5))

print("\n===== ANALYSIS COMPLETE =====")
