import logging
from typing import Annotated

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from ml.risk_model import FEATURE_DEFINITIONS, get_model_bundle, predict_risk


LOGGER = logging.getLogger(__name__)
router = APIRouter()

RiskScore = Annotated[float, Field(ge=0, le=1)]
TrafficIndex = Annotated[float, Field(ge=0, le=10)]
NonNegative = Annotated[float, Field(ge=0)]


class ShipmentRiskInput(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    vehicle_gps_latitude: Annotated[float, Field(ge=-90, le=90)]
    vehicle_gps_longitude: Annotated[float, Field(ge=-180, le=180)]
    fuel_consumption_rate: NonNegative
    traffic_congestion_level: TrafficIndex
    warehouse_inventory_level: NonNegative
    loading_unloading_time: NonNegative
    handling_equipment_availability: RiskScore
    weather_condition_severity: RiskScore
    port_congestion_level: TrafficIndex
    shipping_costs: NonNegative
    supplier_reliability_score: RiskScore
    lead_time_days: NonNegative
    historical_demand: NonNegative
    iot_temperature: Annotated[float, Field(ge=-100, le=100)]
    route_risk_level: TrafficIndex
    customs_clearance_time: NonNegative
    driver_behavior_score: RiskScore
    fatigue_monitoring_score: RiskScore


def _get_bundle():
    try:
        return get_model_bundle()
    except (OSError, ValueError, KeyError, TypeError) as error:
        LOGGER.exception("Unable to load or train the shipment risk model.")
        raise HTTPException(
            status_code=503,
            detail="The shipment risk model is unavailable. Check the configured dataset and server logs.",
        ) from error


@router.get("/risk-model")
def risk_model_info():
    metadata = _get_bundle()["metadata"]
    return {
        "status": "success",
        "model_version": metadata["model_version"],
        "target": metadata["target"],
        "features": [
            {
                **definition,
                "reference_value": metadata["training_medians"][definition["name"]],
                "training_range": metadata["training_ranges"][definition["name"]],
            }
            for definition in FEATURE_DEFINITIONS
        ],
        "holdout_metrics": metadata["holdout_metrics"],
        "probabilities_calibrated": False,
        "training_rows": metadata["training_rows"],
        "holdout_rows": metadata["holdout_rows"],
        "training_window": metadata["training_window"],
        "holdout_window": metadata["holdout_window"],
        "dataset_sha256": metadata["dataset_sha256"],
        "excluded_columns": metadata["excluded_columns"],
        "warning": (
            "Predictions are experimental estimates from the bundled historical dataset; "
            "validate against representative operational data before acting on them."
        ),
    }


@router.post("/predict-risk")
def predict_shipment_risk(shipment: ShipmentRiskInput):
    bundle = _get_bundle()
    return predict_risk(shipment.model_dump(), bundle)
