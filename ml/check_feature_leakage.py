
import pandas as pd

df = pd.read_csv(
    "data/raw/dynamic_supply_chain_logistics_dataset.csv"
)

target = "risk_classification"

print("\n========== FEATURE LEAKAGE ANALYSIS ==========")

candidate_features = [
    "eta_variation_hours",
    "order_fulfillment_status",
    "weather_condition_severity",
    "cargo_condition_status",
    "route_risk_level",
    "delay_probability",
    "delivery_time_deviation",
    "disruption_likelihood_score",
]

for feature in candidate_features:
    print(f"\nFeature: {feature}")

    print(
        df.groupby(target)[feature]
        .agg(["min", "max", "mean", "std"])
        .round(4)
    )

print("\n========== CORRELATION WITH TARGET ENCODING ==========")

df["risk_encoded"] = df[target].map({
    "Low Risk": 0,
    "Moderate Risk": 1,
    "High Risk": 2
})

correlations = (
    df.select_dtypes(include="number")
    .corr()["risk_encoded"]
    .drop("risk_encoded")
    .sort_values(key=abs, ascending=False)
)

print(correlations.round(4))

print("\n========== ANALYSIS COMPLETE ==========")
