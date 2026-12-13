
import pandas as pd

# Load dataset
df = pd.read_csv(
    "data/raw/dynamic_supply_chain_logistics_dataset.csv"
)

print("\n========== FEATURE VALUE ANALYSIS ==========")

important_columns = [
    "disruption_likelihood_score",
    "delay_probability",
    "delivery_time_deviation",
    "eta_variation_hours",
    "cargo_condition_status",
    "route_risk_level",
    "order_fulfillment_status"
]

# Display statistical information
print("\n========== STATISTICAL SUMMARY ==========")

print(
    df[important_columns]
    .describe()
    .round(3)
    .to_string()
)

# Check unique values
print("\n========== UNIQUE VALUE COUNTS ==========")

for column in important_columns:
    print(f"\n{column}")
    print("Unique values:", df[column].nunique())
    print("Sample values:")
    print(df[column].head(10).tolist())

# Compare disruption scores by risk
print("\n========== DISRUPTION SCORE BY RISK ==========")

print(
    df.groupby("risk_classification")[
        "disruption_likelihood_score"
    ]
    .agg(["min", "max", "mean", "median"])
    .round(3)
)

print("\n========== FEATURE ANALYSIS COMPLETE ==========")
