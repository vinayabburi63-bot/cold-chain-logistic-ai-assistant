
from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "dynamic_supply_chain_logistics_dataset.csv"
)

ANOMALY_PATH = (
    PROJECT_ROOT
    / "ml"
    / "anomaly_results.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "ml"
    / "anomaly_explanations.csv"
)


# --------------------------------------------------
# 2. Feature configuration
# --------------------------------------------------

EXCLUDED_COLUMNS = [
    "timestamp",
    "risk_classification",
    "disruption_likelihood_score",
    "delay_probability",
    "delivery_time_deviation",
    "eta_variation_hours"
]

FEATURE_LABELS = {
    "iot_temperature": "IoT temperature",
    "fuel_consumption_rate": "Fuel consumption",
    "traffic_congestion_level": "Traffic congestion",
    "warehouse_inventory_level": "Warehouse inventory",
    "driver_behavior_score": "Driver behavior score",
    "lead_time_days": "Lead time",
    "cargo_condition_status": "Cargo condition",
    "customs_clearance_time": "Customs clearance time",
    "historical_demand": "Historical demand",
    "vehicle_gps_latitude": "Vehicle GPS latitude",
    "fatigue_monitoring_score": "Driver fatigue score",
    "port_congestion_level": "Port congestion",
    "order_fulfillment_status": "Order fulfillment status"
}


# --------------------------------------------------
# 3. Load data
# --------------------------------------------------

print("\nLoading shipment dataset...")

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}"
    )

if not ANOMALY_PATH.exists():
    raise FileNotFoundError(
        f"Anomaly results not found: {ANOMALY_PATH}. "
        "Run anomaly_detection.py first."
    )

df = pd.read_csv(DATA_PATH)
anomaly_df = pd.read_csv(ANOMALY_PATH)

if "timestamp" not in df.columns:
    raise ValueError(
        "Dataset is missing the timestamp column."
    )

if "timestamp" not in anomaly_df.columns:
    raise ValueError(
        "Anomaly results are missing the timestamp column."
    )

if "anomaly_score" not in anomaly_df.columns:
    raise ValueError(
        "Anomaly results are missing anomaly_score."
    )

print("Dataset rows:", len(df))
print("Detected anomaly rows:", len(anomaly_df))


# --------------------------------------------------
# 4. Prepare features
# --------------------------------------------------

print("\nPreparing numerical features...")

missing_columns = [
    col for col in EXCLUDED_COLUMNS
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing expected columns: {missing_columns}"
    )

X = df.drop(columns=EXCLUDED_COLUMNS)

# Keep numerical columns only
X = X.select_dtypes(include=[np.number]).copy()

if X.empty:
    raise ValueError(
        "No numeric features available for analysis."
    )

# Handle infinite and missing values
X = X.replace([np.inf, -np.inf], np.nan)
X = X.fillna(X.median())

if X.isnull().any().any():
    raise ValueError(
        "Some missing values remain after preprocessing."
    )


# --------------------------------------------------
# 5. Reproduce Isolation Forest
# --------------------------------------------------

print("\nRunning Isolation Forest...")

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

model = IsolationForest(
    n_estimators=200,
    contamination=0.05,
    random_state=42,
    n_jobs=-1
)

predictions = model.fit_predict(X_scaled)

# Calculate anomaly scores for the exact row positions.
# Lower/more negative scores indicate more unusual records.
anomaly_scores = model.decision_function(X_scaled)

# Normal records
normal_mask = predictions == 1

normal_records = X.loc[normal_mask]

if normal_records.empty:
    raise ValueError(
        "No normal records available for baseline."
    )

# Calculate baseline statistics using original feature values.
normal_means = normal_records.mean()

normal_stds = (
    normal_records
    .std(ddof=0)
    .replace(0, np.nan)
)

print("Normal records:", len(normal_records))

# Identify anomaly positions
anomaly_positions = np.flatnonzero(
    predictions == -1
)

print("Regenerated anomalies:", len(anomaly_positions))

# Validate anomaly count
if len(anomaly_positions) != len(anomaly_df):
    raise ValueError(
        "Regenerated anomaly count does not match "
        "anomaly_results.csv. Run anomaly_detection.py "
        "again before generating explanations."
    )


# --------------------------------------------------
# 6. Temperature baseline diagnostic
# --------------------------------------------------

print("\n===== TEMPERATURE BASELINE CHECK =====")

if "iot_temperature" in X.columns:

    print("\nOriginal dataset temperature:")

    print(
        df["iot_temperature"].describe()
    )

    print("\nNormal records temperature:")

    print(
        normal_records["iot_temperature"].describe()
    )

    print("\nNormal temperature average:")

    print(
        normal_means["iot_temperature"]
    )

    print("\nNormal temperature standard deviation:")

    print(
        normal_stds["iot_temperature"]
    )

else:
    print(
        "IoT temperature feature is not available."
    )


# --------------------------------------------------
# 7. Generate feature explanations
# --------------------------------------------------

def explain_anomaly(row):
    """
    Identify the three features with the largest
    absolute standardized deviations from normal records.

    Values and averages are calculated using the original
    feature units, not scaled feature values.
    """

    deviations = {}

    for feature in X.columns:

        std = normal_stds[feature]

        if pd.isna(std) or std == 0:
            continue

        value = float(row[feature])

        mean = float(normal_means[feature])

        z_score = (value - mean) / std

        deviations[feature] = {
            "feature": feature,

            "label": FEATURE_LABELS.get(
                feature,
                feature.replace("_", " ").title()
            ),

            "value": value,

            "normal_average": mean,

            "z_score": float(z_score),

            "absolute_deviation": abs(
                float(z_score)
            ),

            "direction": (
                "above" if z_score > 0 else "below"
            )
        }

    # Select the three largest deviations
    top_features = sorted(
        deviations.values(),
        key=lambda item: item["absolute_deviation"],
        reverse=True
    )[:3]

    if not top_features:

        return (
            [],
            "Insufficient feature variation "
            "to explain this anomaly."
        )

    explanation_parts = []

    for item in top_features:

        explanation_parts.append(
            f"{item['label']} was "
            f"{item['absolute_deviation']:.2f} "
            f"standard deviations "
            f"{item['direction']} the normal average"
        )

    explanation = (
        "This shipment was flagged as unusual because "
        + "; ".join(explanation_parts)
        + "."
    )

    return top_features, explanation


# --------------------------------------------------
# 8. Generate explanations for anomalies
# --------------------------------------------------

print("\nGenerating anomaly explanations...")

results = []

for position in anomaly_positions:

    original_row = df.iloc[position]

    feature_row = X.iloc[position]

    top_features, explanation = explain_anomaly(
        feature_row
    )

    result = {
        "timestamp": str(
            original_row["timestamp"]
        ),

        # Score belongs to this exact dataset row.
        "anomaly_score": float(
            anomaly_scores[position]
        ),

        "explanation": explanation,

        "top_features": json.dumps(
            top_features
        )
    }

    results.append(result)


# --------------------------------------------------
# 9. Save explanation results
# --------------------------------------------------

explanations_df = pd.DataFrame(results)

explanations_df.to_csv(
    OUTPUT_PATH,
    index=False
)


# --------------------------------------------------
# 10. Display results
# --------------------------------------------------

print("\n======================================")
print("     ANOMALY EXPLANATION RESULTS")
print("======================================")

print(
    "\nTotal dataset records:",
    len(df)
)

print(
    "Total normal records:",
    len(normal_records)
)

print(
    "Total detected anomalies:",
    len(anomaly_positions)
)

print(
    "Total explanations generated:",
    len(explanations_df)
)

print("\n===== SAMPLE EXPLANATIONS =====")

for _, row in explanations_df.head(5).iterrows():

    print("\nTimestamp:", row["timestamp"])

    print(
        "Anomaly score:",
        round(row["anomaly_score"], 6)
    )

    print(
        "Explanation:",
        row["explanation"]
    )

print("\n======================================")

print("Explanation file saved successfully:")

print(OUTPUT_PATH)

print("======================================")


