import numpy as np
import pandas as pd


DATASET_COLUMNS = (
    "timestamp",
    "vehicle_gps_latitude",
    "vehicle_gps_longitude",
    "fuel_consumption_rate",
    "eta_variation_hours",
    "traffic_congestion_level",
    "warehouse_inventory_level",
    "loading_unloading_time",
    "handling_equipment_availability",
    "order_fulfillment_status",
    "weather_condition_severity",
    "port_congestion_level",
    "shipping_costs",
    "supplier_reliability_score",
    "lead_time_days",
    "historical_demand",
    "iot_temperature",
    "cargo_condition_status",
    "route_risk_level",
    "customs_clearance_time",
    "driver_behavior_score",
    "fatigue_monitoring_score",
    "disruption_likelihood_score",
    "delay_probability",
    "risk_classification",
    "delivery_time_deviation",
)

RISK_LABELS = ("Low Risk", "Moderate Risk", "High Risk")


def validate_shipment_dataset(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Validate the canonical CSV schema and values before training or ingestion."""
    if dataframe.empty:
        raise ValueError("The shipment dataset contains no rows.")
    if not dataframe.columns.is_unique:
        raise ValueError("The shipment dataset contains duplicate column names.")

    missing = sorted(set(DATASET_COLUMNS) - set(dataframe.columns))
    unexpected = sorted(set(dataframe.columns) - set(DATASET_COLUMNS))
    if missing or unexpected:
        details = []
        if missing:
            details.append(f"missing columns: {', '.join(missing)}")
        if unexpected:
            details.append(f"unexpected columns: {', '.join(unexpected)}")
        raise ValueError("Invalid shipment dataset schema; " + "; ".join(details))

    if dataframe["timestamp"].isna().any():
        raise ValueError("The shipment dataset contains an empty timestamp.")
    parsed_timestamps = pd.to_datetime(dataframe["timestamp"], errors="coerce")
    if parsed_timestamps.isna().any():
        raise ValueError("The shipment dataset contains an invalid timestamp.")

    if dataframe["risk_classification"].isna().any():
        raise ValueError("The shipment dataset contains an empty risk classification.")
    invalid_labels = sorted(
        set(dataframe["risk_classification"].astype(str)) - set(RISK_LABELS)
    )
    if invalid_labels:
        raise ValueError(
            "Unknown risk classifications: " + ", ".join(invalid_labels)
        )

    numeric_columns = [
        column for column in DATASET_COLUMNS
        if column not in {"timestamp", "risk_classification"}
    ]
    numeric_values = dataframe[numeric_columns].apply(
        pd.to_numeric, errors="coerce"
    )
    if numeric_values.isna().any().any():
        raise ValueError("The shipment dataset contains missing or non-numeric values.")
    if not np.isfinite(numeric_values.to_numpy(dtype=float)).all():
        raise ValueError("The shipment dataset contains non-finite numeric values.")

    validated = dataframe.loc[:, list(DATASET_COLUMNS)].copy()
    validated["timestamp"] = parsed_timestamps
    validated.loc[:, numeric_columns] = numeric_values
    return validated
