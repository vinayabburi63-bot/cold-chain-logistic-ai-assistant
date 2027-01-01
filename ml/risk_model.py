import hashlib
import logging
import os
import threading
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    f1_score,
)
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from backend.data_validation import RISK_LABELS, validate_shipment_dataset


LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "data" / "raw" / "dynamic_supply_chain_logistics_dataset.csv"
MODEL_VERSION = 3
HOLDOUT_FRACTION = 0.2
RISK_FEATURES = (
    "vehicle_gps_latitude",
    "vehicle_gps_longitude",
    "fuel_consumption_rate",
    "traffic_congestion_level",
    "warehouse_inventory_level",
    "loading_unloading_time",
    "handling_equipment_availability",
    "weather_condition_severity",
    "port_congestion_level",
    "shipping_costs",
    "supplier_reliability_score",
    "lead_time_days",
    "historical_demand",
    "iot_temperature",
    "route_risk_level",
    "customs_clearance_time",
    "driver_behavior_score",
    "fatigue_monitoring_score",
)

FEATURE_DEFINITIONS = (
    {"name": "vehicle_gps_latitude", "label": "Vehicle latitude", "minimum": -90, "maximum": 90, "unit": "degrees"},
    {"name": "vehicle_gps_longitude", "label": "Vehicle longitude", "minimum": -180, "maximum": 180, "unit": "degrees"},
    {"name": "fuel_consumption_rate", "label": "Fuel consumption rate", "minimum": 0, "maximum": 1000, "unit": "dataset units"},
    {"name": "traffic_congestion_level", "label": "Traffic congestion", "minimum": 0, "maximum": 10, "unit": "index (0–10)"},
    {"name": "warehouse_inventory_level", "label": "Warehouse inventory", "minimum": 0, "maximum": 1_000_000_000, "unit": "dataset units"},
    {"name": "loading_unloading_time", "label": "Loading / unloading time", "minimum": 0, "maximum": 10_000, "unit": "hours"},
    {"name": "handling_equipment_availability", "label": "Handling equipment availability", "minimum": 0, "maximum": 1, "unit": "fraction (0–1)"},
    {"name": "weather_condition_severity", "label": "Weather severity", "minimum": 0, "maximum": 1, "unit": "fraction (0–1)"},
    {"name": "port_congestion_level", "label": "Port congestion", "minimum": 0, "maximum": 10, "unit": "index (0–10)"},
    {"name": "shipping_costs", "label": "Shipping cost", "minimum": 0, "maximum": 1_000_000_000, "unit": "dataset currency units"},
    {"name": "supplier_reliability_score", "label": "Supplier reliability", "minimum": 0, "maximum": 1, "unit": "score (0–1)"},
    {"name": "lead_time_days", "label": "Lead time", "minimum": 0, "maximum": 100_000, "unit": "days"},
    {"name": "historical_demand", "label": "Historical demand", "minimum": 0, "maximum": 1_000_000_000, "unit": "dataset units"},
    {"name": "iot_temperature", "label": "Cargo temperature", "minimum": -100, "maximum": 100, "unit": "°C"},
    {"name": "route_risk_level", "label": "Route risk", "minimum": 0, "maximum": 10, "unit": "index (0–10)"},
    {"name": "customs_clearance_time", "label": "Customs clearance time", "minimum": 0, "maximum": 10_000, "unit": "hours"},
    {"name": "driver_behavior_score", "label": "Driver behavior score", "minimum": 0, "maximum": 1, "unit": "score (0–1)"},
    {"name": "fatigue_monitoring_score", "label": "Fatigue monitoring score", "minimum": 0, "maximum": 1, "unit": "score (0–1)"},
)

_MODEL_LOCK = threading.Lock()
_CACHED_BUNDLE = None
_CACHED_BUNDLE_KEY = None
_EXPLANATION_METHOD = (
    "One-feature-at-a-time comparison with the training-set median. "
    "This is model sensitivity, not a causal explanation; correlated inputs can overlap."
)


def dataset_path_from_environment() -> Path:
    configured_path = os.getenv(
        "RISK_DATASET_PATH",
        os.getenv("SHIPMENT_DATASET_PATH", str(DATASET_PATH)),
    )
    return Path(configured_path).expanduser()


def model_path_from_environment() -> Path:
    configured_path = os.getenv("RISK_MODEL_PATH")
    if configured_path:
        return Path(configured_path).expanduser()
    return PROJECT_ROOT / "ml" / "artifacts" / "shipment-risk.joblib"


def _dataset_sha256(dataset_path: Path) -> str:
    stat = dataset_path.stat()
    return _cached_dataset_sha256(
        str(dataset_path),
        stat.st_mtime_ns,
        stat.st_ctime_ns,
        stat.st_size,
    )


@lru_cache(maxsize=8)
def _cached_dataset_sha256(
    path_string: str,
    modified_time: int,
    changed_time: int,
    file_size: int,
) -> str:
    del modified_time, changed_time, file_size
    return hashlib.sha256(Path(path_string).read_bytes()).hexdigest()


def _chronological_holdout(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    unique_timestamps = data["timestamp"].drop_duplicates().sort_values()
    if len(unique_timestamps) < 2:
        raise ValueError(
            "At least two distinct timestamps are required for a chronological holdout."
        )

    split_index = min(
        max(int(len(unique_timestamps) * (1 - HOLDOUT_FRACTION)), 1),
        len(unique_timestamps) - 1,
    )
    holdout_start = unique_timestamps.iloc[split_index]
    return (
        data.loc[data["timestamp"] < holdout_start],
        data.loc[data["timestamp"] >= holdout_start],
    )


def train_model(dataset_path: Path = DATASET_PATH) -> dict:
    """Fit a deterministic random-forest model on past rows, evaluating on later rows."""
    dataset_path = Path(dataset_path)
    raw = pd.read_csv(dataset_path)
    data = validate_shipment_dataset(raw)
    data = data.sort_values("timestamp", kind="mergesort").reset_index(drop=True)

    if len(data) < 20:
        raise ValueError("At least 20 validated shipments are required for training.")

    train_data, holdout_data = _chronological_holdout(data)
    if train_data["risk_classification"].nunique() < 2:
        raise ValueError("The chronological training window must contain at least two risk classes.")

    train_features = train_data.loc[:, RISK_FEATURES].astype(float)
    holdout_features = holdout_data.loc[:, RISK_FEATURES].astype(float)
    train_labels = train_data["risk_classification"]
    holdout_labels = holdout_data["risk_classification"]

    estimator = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(
            n_estimators=250,
            max_features="sqrt",
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )),
    ])
    estimator.fit(train_features, train_labels)
    predictions = estimator.predict(holdout_features)
    classifier = estimator.named_steps["classifier"]

    majority_baseline = DummyClassifier(strategy="most_frequent")
    majority_baseline.fit(train_features, train_labels)
    baseline_predictions = majority_baseline.predict(holdout_features)

    return {
        "model": estimator,
        "metadata": {
            "model_version": MODEL_VERSION,
            "target": "risk_classification",
            "feature_columns": list(RISK_FEATURES),
            "excluded_columns": {
                "timestamp": "Used only to order the split; not an input.",
                "disruption_likelihood_score": "Directly determines every target label in the supplied dataset.",
                "delay_probability": "Outcome-derived field.",
                "delivery_time_deviation": "Post-delivery outcome.",
                "eta_variation_hours": "Observed delay/ETA outcome.",
                "order_fulfillment_status": "Fulfillment outcome, unavailable at initial risk assessment.",
                "cargo_condition_status": "Observed cargo outcome, unavailable at initial risk assessment.",
                "risk_classification": "Target label.",
            },
            "dataset_sha256": _dataset_sha256(dataset_path),
            "training_rows": int(len(train_data)),
            "holdout_rows": int(len(holdout_data)),
            "training_window": [
                train_data["timestamp"].iloc[0].isoformat(),
                train_data["timestamp"].iloc[-1].isoformat(),
            ],
            "holdout_window": [
                holdout_data["timestamp"].iloc[0].isoformat(),
                holdout_data["timestamp"].iloc[-1].isoformat(),
            ],
            "holdout_metrics": {
                "macro_f1": float(f1_score(
                    holdout_labels, predictions, labels=RISK_LABELS,
                    average="macro", zero_division=0,
                )),
                "balanced_accuracy": float(balanced_accuracy_score(
                    holdout_labels, predictions,
                )),
                "majority_baseline_macro_f1": float(f1_score(
                    holdout_labels, baseline_predictions, labels=RISK_LABELS,
                    average="macro", zero_division=0,
                )),
                "majority_baseline_balanced_accuracy": float(
                    balanced_accuracy_score(holdout_labels, baseline_predictions)
                ),
                "classification_report": classification_report(
                    holdout_labels, predictions, labels=RISK_LABELS,
                    output_dict=True, zero_division=0,
                ),
            },
            "holdout_class_counts": {
                label: int((holdout_labels == label).sum())
                for label in RISK_LABELS
            },
            "training_medians": {
                feature: float(value)
                for feature, value in train_features.median().items()
            },
            "training_ranges": {
                feature: {
                    "minimum": float(train_features[feature].min()),
                    "maximum": float(train_features[feature].max()),
                }
                for feature in RISK_FEATURES
            },
            "feature_importance": {
                feature: float(importance)
                for feature, importance in sorted(
                    zip(RISK_FEATURES, classifier.feature_importances_),
                    key=lambda item: item[1],
                    reverse=True,
                )
            },
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        },
    }


def _write_bundle(bundle: dict, model_path: Path) -> None:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = model_path.with_name(
        f".{model_path.name}.{os.getpid()}.tmp"
    )
    try:
        joblib.dump(bundle, temporary_path)
        os.replace(temporary_path, model_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def get_model_bundle() -> dict:
    """Load a trusted, current artifact or train and persist it on first use."""
    global _CACHED_BUNDLE, _CACHED_BUNDLE_KEY

    dataset_path = dataset_path_from_environment()
    model_path = model_path_from_environment()
    dataset_hash = _dataset_sha256(dataset_path)

    with _MODEL_LOCK:
        artifact_stat = (
            (model_path.stat().st_mtime_ns, model_path.stat().st_size)
            if model_path.is_file()
            else None
        )
        cache_key = (
            str(dataset_path),
            dataset_hash,
            str(model_path),
            artifact_stat,
        )
        if _CACHED_BUNDLE is not None and _CACHED_BUNDLE_KEY == cache_key:
            return _CACHED_BUNDLE

        if model_path.is_file():
            bundle = joblib.load(model_path)
            metadata = bundle.get("metadata", {})
            if (
                metadata.get("model_version") == MODEL_VERSION
                and metadata.get("dataset_sha256") == dataset_hash
                and metadata.get("feature_columns") == list(RISK_FEATURES)
            ):
                _CACHED_BUNDLE = bundle
                _CACHED_BUNDLE_KEY = cache_key
                return bundle
            LOGGER.warning("Risk model artifact is stale; retraining from the configured dataset.")

        bundle = train_model(dataset_path)
        _write_bundle(bundle, model_path)
        artifact_stat = (model_path.stat().st_mtime_ns, model_path.stat().st_size)
        _CACHED_BUNDLE = bundle
        _CACHED_BUNDLE_KEY = (
            str(dataset_path),
            dataset_hash,
            str(model_path),
            artifact_stat,
        )
        LOGGER.info(
            "Trained risk model on %s rows; chronological holdout macro-F1 %.4f.",
            bundle["metadata"]["training_rows"],
            bundle["metadata"]["holdout_metrics"]["macro_f1"],
        )
        return bundle


def predict_risk(features: dict[str, float], bundle: dict) -> dict:
    metadata = bundle["metadata"]
    feature_frame = pd.DataFrame(
        [{feature: features[feature] for feature in RISK_FEATURES}],
        columns=RISK_FEATURES,
        dtype=float,
    )
    estimator = bundle["model"]
    predicted_label = str(estimator.predict(feature_frame)[0])
    class_probabilities = estimator.predict_proba(feature_frame)[0]
    probabilities = {
        str(label): float(probability)
        for label, probability in zip(estimator.classes_, class_probabilities)
    }

    local_effects = []
    for feature in RISK_FEATURES:
        baseline = feature_frame.copy()
        baseline.loc[0, feature] = metadata["training_medians"][feature]
        baseline_probability = float(
            estimator.predict_proba(baseline)[0][
                list(estimator.classes_).index(predicted_label)
            ]
        )
        observed_probability = probabilities[predicted_label]
        local_effects.append({
            "feature": feature,
            "label": next(
                definition["label"]
                for definition in FEATURE_DEFINITIONS
                if definition["name"] == feature
            ),
            "value": float(feature_frame.loc[0, feature]),
            "reference_value": float(metadata["training_medians"][feature]),
            "probability_change": observed_probability - baseline_probability,
        })
    local_effects.sort(
        key=lambda effect: abs(effect["probability_change"]),
        reverse=True,
    )

    out_of_training_range = [
        feature for feature in RISK_FEATURES
        if (
            feature_frame.loc[0, feature] < metadata["training_ranges"][feature]["minimum"]
            or feature_frame.loc[0, feature] > metadata["training_ranges"][feature]["maximum"]
        )
    ]

    return {
        "status": "success",
        "predicted_risk": predicted_label,
        "probabilities": {
            label: probabilities.get(label, 0.0) for label in RISK_LABELS
        },
        "explanations": local_effects[:5],
        "explanation_method": _EXPLANATION_METHOD,
        "probabilities_calibrated": False,
        "out_of_training_range_features": out_of_training_range,
        "model": {
            "model_version": metadata["model_version"],
            "dataset_sha256": metadata["dataset_sha256"],
            "holdout_metrics": metadata["holdout_metrics"],
        },
    }
