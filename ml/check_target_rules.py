
import pandas as pd
import numpy as np

df = pd.read_csv(
    "data/raw/dynamic_supply_chain_logistics_dataset.csv"
)

print("\n========== CHECK TARGET RULES ==========")

# Test whether disruption score determines risk
conditions = [
    df["disruption_likelihood_score"] < 0.3,
    (df["disruption_likelihood_score"] >= 0.3) &
    (df["disruption_likelihood_score"] < 0.7),
    df["disruption_likelihood_score"] >= 0.7
]

predicted_risk = np.select(
    conditions,
    ["Low Risk", "Moderate Risk", "High Risk"],
    default="Unknown"
)

df["predicted_risk"] = predicted_risk

# Compare generated labels with actual labels
print("\nRule-based prediction accuracy:")

accuracy = (
    df["predicted_risk"] == df["risk_classification"]
).mean() * 100

print(f"{accuracy:.2f}%")

print("\n========== MISMATCHES ==========")

mismatches = df[
    df["predicted_risk"] != df["risk_classification"]
]

print("Total mismatches:", len(mismatches))

if len(mismatches) > 0:
    print(
        mismatches[
            [
                "disruption_likelihood_score",
                "predicted_risk",
                "risk_classification"
            ]
        ].head(20).to_string(index=False)
    )

print("\n========== CROSS TABULATION ==========")

print(
    pd.crosstab(
        df["predicted_risk"],
        df["risk_classification"]
    )
)

print("\n========== CHECK COMPLETE ==========")
