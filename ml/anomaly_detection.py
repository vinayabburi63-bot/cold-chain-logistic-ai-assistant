
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

# Load dataset
df = pd.read_csv(
    "data/raw/dynamic_supply_chain_logistics_dataset.csv"
)

# Select operational features only
excluded = [
    "timestamp",
    "risk_classification",
    "disruption_likelihood_score",
    "delay_probability",
    "delivery_time_deviation",
    "eta_variation_hours"
]

X = df.drop(columns=excluded)

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train Isolation Forest
model = IsolationForest(
    n_estimators=200,
    contamination=0.05,
    random_state=42,
    n_jobs=-1
)

predictions = model.fit_predict(X_scaled)

# Convert predictions
df["anomaly"] = predictions

df["anomaly_status"] = df["anomaly"].map({
    1: "Normal",
    -1: "Anomaly"
})

# Results
print("\n===== ANOMALY DETECTION RESULTS =====")

print(df["anomaly_status"].value_counts())

print("\n===== ANOMALY PERCENTAGE =====")

print(
    df["anomaly_status"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

# Show sample anomalies
print("\n===== SAMPLE ANOMALOUS SHIPMENTS =====")

print(
    df[df["anomaly_status"] == "Anomaly"]
    .head(10)[[
        "iot_temperature",
        "fuel_consumption_rate",
        "traffic_congestion_level",
        "warehouse_inventory_level",
        "anomaly_status"
    ]]
)

print("\n===== ANALYSIS COMPLETE =====")
