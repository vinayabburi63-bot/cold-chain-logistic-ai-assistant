
import pandas as pd
import numpy as np

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

df = pd.read_csv(
    "data/raw/dynamic_supply_chain_logistics_dataset.csv"
)

excluded = [
    "timestamp",
    "risk_classification",
    "disruption_likelihood_score",
    "delay_probability",
    "delivery_time_deviation",
    "eta_variation_hours"
]

X = df.drop(columns=excluded)

# Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

scaled_df = pd.DataFrame(
    X_scaled,
    columns=X.columns
)

# Train anomaly detector
model = IsolationForest(
    n_estimators=200,
    contamination=0.05,
    random_state=42,
    n_jobs=-1
)

predictions = model.fit_predict(X_scaled)

scores = model.decision_function(X_scaled)

df["anomaly_status"] = np.where(
    predictions == -1,
    "Anomaly",
    "Normal"
)

df["anomaly_score"] = scores

# Get anomalous records
anomalies = df[
    df["anomaly_status"] == "Anomaly"
].copy()

# Find the most unusual record
record_index = anomalies["anomaly_score"].idxmin()

# Calculate feature deviations for that record
deviations = scaled_df.loc[record_index].abs()

deviations = deviations.sort_values(
    ascending=False
)

print("\n===== MOST UNUSUAL SHIPMENT =====")

print(
    df.loc[record_index, [
        "timestamp",
        "anomaly_status",
        "anomaly_score"
    ]]
)

print("\n===== TOP 10 UNUSUAL FEATURES =====")

print(deviations.head(10).round(3))

print("\n===== ANALYSIS COMPLETE =====")
