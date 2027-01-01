
import json
import logging
from functools import lru_cache
from pathlib import Path

import pandas as pd

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from backend.database import engine


router = APIRouter()
LOGGER = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ANOMALY_FILE = PROJECT_ROOT / "ml" / "anomaly_results.csv"
EXPLANATION_FILE = PROJECT_ROOT / "ml" / "anomaly_explanations.csv"

VALID_RISKS = {"High Risk", "Moderate Risk", "Low Risk"}
VALID_SEVERITIES = {"All", "Critical", "Warning"}
VALID_STATUSES = {"All", "Open", "Resolved"}


# ==========================================
# COMMON HELPERS
# ==========================================

def safe_round(value, digits=2):
    if value is None or pd.isna(value):
        return None
    return round(float(value), digits)


def safe_float(value):
    if value is None or pd.isna(value):
        return None
    return float(value)


def load_csv_cached(path_string, modified_time, file_size):
    """Cache CSV data using file modification time and size."""
    return pd.read_csv(path_string)


def get_csv(path):
    if not path.exists():
        return None

    stat = path.stat()

    return load_csv_cached(
        str(path),
        stat.st_mtime_ns,
        stat.st_size
    ).copy()


# ==========================================
# 1. RISK SUMMARY
# ==========================================

@router.get("/risk-summary")
def risk_summary():

    query = text("""
        SELECT
            risk_classification,
            COUNT(*) AS total
        FROM dbo.supply_chain
        GROUP BY risk_classification
    """)

    try:
        with engine.connect() as connection:
            rows = connection.execute(query).mappings().all()

        data = {
            row["risk_classification"]: row["total"]
            for row in rows
        }

        return {
            "status": "success",
            "risk_summary": data
        }

    except SQLAlchemyError:
        LOGGER.exception("Shipment risk summary query failed.")
        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve shipment risk summary."
        )


# ==========================================
# 2. SHIPMENT SUMMARY
# ==========================================

@router.get("/summary")
def shipment_summary():

    query = text("""
        SELECT
            COUNT(*) AS total_shipments,

            SUM(CASE WHEN risk_classification = 'High Risk'
                THEN 1 ELSE 0 END) AS high_risk,

            SUM(CASE WHEN risk_classification = 'Moderate Risk'
                THEN 1 ELSE 0 END) AS moderate_risk,

            SUM(CASE WHEN risk_classification = 'Low Risk'
                THEN 1 ELSE 0 END) AS low_risk

        FROM dbo.supply_chain
    """)

    try:
        with engine.connect() as connection:
            row = connection.execute(query).mappings().one()

        total = row["total_shipments"] or 0

        high = row["high_risk"] or 0
        moderate = row["moderate_risk"] or 0
        low = row["low_risk"] or 0

        return {
            "status": "success",
            "total_shipments": total,
            "high_risk": high,
            "moderate_risk": moderate,
            "low_risk": low,
            "risk_percentages": {
                "high_risk": round(high / total * 100, 2) if total else 0,
                "moderate_risk": round(moderate / total * 100, 2) if total else 0,
                "low_risk": round(low / total * 100, 2) if total else 0
            }
        }

    except SQLAlchemyError:
        LOGGER.exception("Shipment summary query failed.")
        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve shipment summary."
        )


# ==========================================
# 3. DELAY ANALYSIS
# ==========================================

@router.get("/delay-analysis")
def delay_analysis():

    overall_query = text("""
        SELECT
            COUNT(*) AS total_records,

            AVG(eta_variation_hours) AS average_eta_variation,
            MIN(eta_variation_hours) AS minimum_eta_variation,
            MAX(eta_variation_hours) AS maximum_eta_variation,

            AVG(delivery_time_deviation) AS average_delivery_deviation,
            MIN(delivery_time_deviation) AS minimum_delivery_deviation,
            MAX(delivery_time_deviation) AS maximum_delivery_deviation,

            AVG(delay_probability) AS average_delay_probability

        FROM dbo.supply_chain
    """)

    risk_query = text("""
        SELECT
            risk_classification,
            COUNT(*) AS total_shipments,
            AVG(delay_probability) AS average_delay_probability,
            AVG(delivery_time_deviation) AS average_delivery_deviation

        FROM dbo.supply_chain
        GROUP BY risk_classification
    """)

    try:
        with engine.connect() as connection:
            overall = connection.execute(
                overall_query
            ).mappings().one()

            risk_results = connection.execute(
                risk_query
            ).mappings().all()

        risk_breakdown = {
            row["risk_classification"]: {
                "total_shipments": row["total_shipments"],
                "average_delay_probability": safe_round(
                    row["average_delay_probability"], 4
                ),
                "average_delivery_deviation": safe_round(
                    row["average_delivery_deviation"], 4
                )
            }
            for row in risk_results
        }

        return {
            "status": "success",
            "total_records": overall["total_records"],
            "eta_variation": {
                "average": safe_round(overall["average_eta_variation"]),
                "minimum": safe_round(overall["minimum_eta_variation"]),
                "maximum": safe_round(overall["maximum_eta_variation"])
            },
            "delivery_deviation": {
                "average": safe_round(overall["average_delivery_deviation"]),
                "minimum": safe_round(overall["minimum_delivery_deviation"]),
                "maximum": safe_round(overall["maximum_delivery_deviation"])
            },
            "average_delay_probability": safe_round(
                overall["average_delay_probability"], 4
            ),
            "risk_breakdown": risk_breakdown
        }

    except SQLAlchemyError:
        LOGGER.exception("Shipment delay analysis query failed.")
        raise HTTPException(
            status_code=500,
            detail="Unable to calculate shipment delay analysis."
        )


# ==========================================
# 4. MONTHLY SHIPMENT TREND
# ==========================================

@router.get("/monthly-trend")
def monthly_trend():

    query = text("""
        SELECT
            YEAR(event_time) AS year,
            MONTH(event_time) AS month,
            COUNT(*) AS total_shipments,

            SUM(CASE WHEN risk_classification = 'High Risk'
                THEN 1 ELSE 0 END) AS high_risk,

            SUM(CASE WHEN risk_classification = 'Moderate Risk'
                THEN 1 ELSE 0 END) AS moderate_risk,

            SUM(CASE WHEN risk_classification = 'Low Risk'
                THEN 1 ELSE 0 END) AS low_risk

        FROM dbo.supply_chain

        GROUP BY YEAR(event_time), MONTH(event_time)

        ORDER BY year, month
    """)

    try:
        with engine.connect() as connection:
            rows = connection.execute(query).mappings().all()

        return {
            "status": "success",
            "monthly_trend": [dict(row) for row in rows]
        }

    except SQLAlchemyError:
        LOGGER.exception("Monthly shipment trend query failed.")
        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve monthly shipment trends."
        )


# ==========================================
# 5. ANOMALY DETECTION
# ==========================================

@router.get("/anomalies")
def get_anomalies(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=10, ge=1, le=100),
    search: str = Query(default=""),
    risk: str = Query(default="All"),
    min_temp: float | None = Query(default=None),
    max_temp: float | None = Query(default=None)
):

    if risk != "All" and risk not in VALID_RISKS:
        raise HTTPException(
            status_code=400,
            detail="Invalid risk classification."
        )

    if min_temp is not None and max_temp is not None:
        if min_temp > max_temp:
            raise HTTPException(
                status_code=400,
                detail="Minimum temperature cannot exceed maximum temperature."
            )

    df = get_csv(ANOMALY_FILE)

    if df is None:
        raise HTTPException(
            status_code=404,
            detail="Anomaly results file not found. Run anomaly detection first."
        )

    required_columns = {
        "timestamp",
        "risk_classification",
        "iot_temperature",
        "anomaly_score"
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise HTTPException(
            status_code=500,
            detail=f"Anomaly CSV missing columns: {sorted(missing)}"
        )

    total_anomalies = len(df)

    if search.strip():
        df = df[
            df["timestamp"].astype(str).str.contains(
                search.strip(),
                case=False,
                na=False,
                regex=False
            )
        ]

    if risk != "All":
        df = df[df["risk_classification"] == risk]

    temperatures = pd.to_numeric(
        df["iot_temperature"],
        errors="coerce"
    )

    if min_temp is not None:
        df = df[temperatures >= min_temp]

    if max_temp is not None:
        temperatures = pd.to_numeric(
            df["iot_temperature"],
            errors="coerce"
        )
        df = df[temperatures <= max_temp]

    df = df.sort_values(
        by="anomaly_score",
        ascending=True
    )

    total_filtered = len(df)
    total_pages = (
        (total_filtered + page_size - 1) // page_size
    )

    start = (page - 1) * page_size
    records = df.iloc[start:start + page_size].copy()

    records["timestamp"] = records["timestamp"].astype(str)

    records = records.astype(object).where(
        pd.notna(records), None
    )

    return {
        "status": "success",
        "total_anomalies": total_anomalies,
        "total_filtered": total_filtered,
        "page": page,
        "page_size": page_size,
        "total_pages": total_pages,
        "displayed_records": len(records),
        "anomalies": records.to_dict(orient="records")
    }


# ==========================================
# 6. AI ANOMALY EXPLANATION
# ==========================================

@router.get("/anomalies/{timestamp}/explanation")
def get_anomaly_explanation(timestamp: str):

    df = get_csv(EXPLANATION_FILE)

    if df is None:
        raise HTTPException(
            status_code=404,
            detail="Anomaly explanations file not found."
        )

    required = {
        "timestamp",
        "anomaly_score",
        "explanation",
        "top_features"
    }

    if not required.issubset(df.columns):
        raise HTTPException(
            status_code=500,
            detail="Explanation CSV has missing columns."
        )

    records = df[
        df["timestamp"].astype(str) == timestamp
    ]

    if records.empty:
        raise HTTPException(
            status_code=404,
            detail="No anomaly explanation found for this timestamp."
        )

    record = records.iloc[0]

    try:
        top_features = json.loads(record["top_features"])
    except (json.JSONDecodeError, TypeError):
        top_features = []

    return {
        "status": "success",
        "timestamp": str(record["timestamp"]),
        "anomaly_score": safe_float(record["anomaly_score"]),
        "explanation": str(record["explanation"]),
        "top_features": top_features
    }


# ==========================================
# 7. SHIPMENT DETAIL
# ==========================================

@router.get("/shipment/{timestamp}")
def get_shipment_detail(timestamp: str):

    try:
        shipment_time = pd.to_datetime(
            timestamp,
            errors="raise"
        ).to_pydatetime()

    except (ValueError, TypeError):
        raise HTTPException(
            status_code=400,
            detail="Invalid timestamp format. Use YYYY-MM-DD HH:MM:SS."
        )

    query = text("""
        SELECT
            event_time,
            vehicle_gps_latitude,
            vehicle_gps_longitude,
            iot_temperature,
            fuel_consumption_rate,
            traffic_congestion_level,
            cargo_condition_status,
            risk_classification,
            delay_probability,
            eta_variation_hours,
            delivery_time_deviation
        FROM dbo.supply_chain
        WHERE event_time = :event_time
    """)

    try:
        with engine.connect() as connection:
            result = connection.execute(
                query,
                {"event_time": shipment_time}
            ).mappings().first()

        if result is None:
            raise HTTPException(
                status_code=404,
                detail="Shipment not found for this timestamp."
            )

        shipment = dict(result)

        timestamp_key = pd.Timestamp(shipment["event_time"])
        response_timestamp = timestamp_key.strftime(
            "%Y-%m-%d %H:%M:%S"
        )

        anomaly_status = {
            "is_anomaly": False,
            "anomaly_score": None
        }

        anomaly_df = get_csv(ANOMALY_FILE)

        if anomaly_df is not None:
            anomaly_df["timestamp"] = pd.to_datetime(
                anomaly_df["timestamp"],
                errors="coerce"
            )

            matching = anomaly_df[
                anomaly_df["timestamp"] == timestamp_key
            ]

            if not matching.empty:
                anomaly_status = {
                    "is_anomaly": True,
                    "anomaly_score": safe_float(
                        matching.iloc[0]["anomaly_score"]
                    )
                }

        explanation = None
        top_features = []

        explanation_df = get_csv(EXPLANATION_FILE)

        if explanation_df is not None:
            explanation_df["timestamp"] = pd.to_datetime(
                explanation_df["timestamp"],
                errors="coerce"
            )

            matching = explanation_df[
                explanation_df["timestamp"] == timestamp_key
            ]

            if not matching.empty:
                record = matching.iloc[0]

                explanation = str(record["explanation"])

                try:
                    top_features = json.loads(
                        record["top_features"]
                    )
                except (json.JSONDecodeError, TypeError):
                    top_features = []

        return {
            "status": "success",
            "shipment": {
                "timestamp": response_timestamp,
                "location": {
                    "latitude": safe_float(
                        shipment["vehicle_gps_latitude"]
                    ),
                    "longitude": safe_float(
                        shipment["vehicle_gps_longitude"]
                    )
                },
                "temperature": safe_float(shipment["iot_temperature"]),
                "fuel_consumption_rate": safe_float(
                    shipment["fuel_consumption_rate"]
                ),
                "traffic_congestion_level": safe_float(
                    shipment["traffic_congestion_level"]
                ),
                "cargo_condition_status": shipment["cargo_condition_status"],
                "risk_classification": shipment["risk_classification"],
                "delay_probability": safe_float(
                    shipment["delay_probability"]
                ),
                "eta_variation_hours": safe_float(
                    shipment["eta_variation_hours"]
                ),
                "delivery_time_deviation": safe_float(
                    shipment["delivery_time_deviation"]
                )
            },
            "anomaly": anomaly_status,
            "ai_explanation": {
                "explanation": explanation,
                "top_features": top_features
            }
        }

    except HTTPException:
        raise

    except SQLAlchemyError:
        LOGGER.exception("Shipment detail query failed.")
        raise HTTPException(
            status_code=500,
            detail="Database error while retrieving shipment details."
        )


# ==========================================
# 8. TEMPERATURE MONITORING CONFIGURATION
# ==========================================

class TemperatureThresholdUpdate(BaseModel):
    min_temperature: float = Field(
        ...,
        description="Minimum allowed temperature"
    )

    max_temperature: float = Field(
        ...,
        description="Maximum allowed temperature"
    )


def ensure_temperature_tables():

    create_tables_query = text("""
        IF OBJECT_ID('dbo.temperature_threshold_config', 'U') IS NULL
        BEGIN
            CREATE TABLE dbo.temperature_threshold_config (
                config_id INT NOT NULL PRIMARY KEY,
                min_temperature FLOAT NOT NULL,
                max_temperature FLOAT NOT NULL,
                updated_at DATETIME2 NOT NULL
                    DEFAULT SYSDATETIME()
            );
        END;

        IF NOT EXISTS (
            SELECT 1
            FROM dbo.temperature_threshold_config
            WHERE config_id = 1
        )
        BEGIN
            INSERT INTO dbo.temperature_threshold_config
                (config_id, min_temperature, max_temperature)
            VALUES (1, 2.0, 8.0);
        END;

        IF OBJECT_ID('dbo.temperature_alerts', 'U') IS NULL
        BEGIN
            CREATE TABLE dbo.temperature_alerts (
                alert_id INT IDENTITY(1,1) PRIMARY KEY,
                event_time DATETIME2 NOT NULL UNIQUE,
                temperature FLOAT NOT NULL,
                severity VARCHAR(20) NOT NULL,
                message NVARCHAR(500) NOT NULL,
                status VARCHAR(20) NOT NULL
                    DEFAULT 'Open',
                created_at DATETIME2 NOT NULL
                    DEFAULT SYSDATETIME()
            );
        END;
    """)

    with engine.begin() as connection:
        connection.execute(create_tables_query)


# ==========================================
# TEMPERATURE ALERT REFRESH
# ==========================================

def refresh_temperature_alert_history():
    """
    Generate or update alerts from historical shipment records.

    Existing manually resolved alerts remain resolved when their
    source event is still outside the configured thresholds.
    """

    merge_query = text("""
        MERGE dbo.temperature_alerts WITH (HOLDLOCK) AS target

        USING (
            SELECT
                event_time,
                CAST(iot_temperature AS FLOAT) AS temperature,

                CASE
                    WHEN iot_temperature > config.max_temperature
                        THEN 'Critical'
                    WHEN iot_temperature < config.min_temperature
                        THEN 'Warning'
                END AS severity,

                CASE
                    WHEN iot_temperature > config.max_temperature
                        THEN CONCAT(
                            'Temperature ',
                            CAST(iot_temperature AS VARCHAR(40)),
                            '°C is above maximum ',
                            CAST(config.max_temperature AS VARCHAR(40)),
                            '°C.'
                        )

                    WHEN iot_temperature < config.min_temperature
                        THEN CONCAT(
                            'Temperature ',
                            CAST(iot_temperature AS VARCHAR(40)),
                            '°C is below minimum ',
                            CAST(config.min_temperature AS VARCHAR(40)),
                            '°C.'
                        )
                END AS message

            FROM dbo.supply_chain
            CROSS JOIN dbo.temperature_threshold_config AS config

            WHERE config.config_id = 1
              AND iot_temperature IS NOT NULL
              AND (
                    iot_temperature > config.max_temperature
                    OR iot_temperature < config.min_temperature
              )
        ) AS source

        ON target.event_time = source.event_time

        WHEN MATCHED THEN
            UPDATE SET
                target.temperature = source.temperature,
                target.severity = source.severity,
                target.message = source.message

        WHEN NOT MATCHED BY TARGET THEN
            INSERT (
                event_time,
                temperature,
                severity,
                message,
                status
            )
            VALUES (
                source.event_time,
                source.temperature,
                source.severity,
                source.message,
                'Open'
            )

        WHEN NOT MATCHED BY SOURCE THEN
            UPDATE SET
                target.status = 'Resolved';
    """)

    with engine.begin() as connection:
        connection.execute(merge_query)


# ==========================================
# 9. GET TEMPERATURE THRESHOLDS
# ==========================================

@router.get("/temperature/config")
def get_temperature_config():

    ensure_temperature_tables()

    query = text("""
        SELECT
            min_temperature,
            max_temperature,
            updated_at
        FROM dbo.temperature_threshold_config
        WHERE config_id = 1
    """)

    try:
        with engine.connect() as connection:
            row = connection.execute(query).mappings().one()

        return {
            "status": "success",
            "thresholds": {
                "min_temperature": float(row["min_temperature"]),
                "max_temperature": float(row["max_temperature"]),
                "unit": "°C",
                "updated_at": str(row["updated_at"])
            },
            "note": (
                "These are configurable demo thresholds. Set limits "
                "according to actual cargo requirements before operational use."
            )
        }

    except SQLAlchemyError:
        LOGGER.exception("Temperature configuration query failed.")
        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve temperature configuration."
        )


# ==========================================
# 10. UPDATE TEMPERATURE THRESHOLDS
# ==========================================

@router.put("/temperature/config")
def update_temperature_config(payload: TemperatureThresholdUpdate):

    if payload.min_temperature >= payload.max_temperature:
        raise HTTPException(
            status_code=400,
            detail="Minimum temperature must be lower than maximum temperature."
        )

    ensure_temperature_tables()

    update_query = text("""
        UPDATE dbo.temperature_threshold_config
        SET
            min_temperature = :min_temperature,
            max_temperature = :max_temperature,
            updated_at = SYSDATETIME()
        WHERE config_id = 1
    """)

    try:
        with engine.begin() as connection:
            connection.execute(
                update_query,
                {
                    "min_temperature": payload.min_temperature,
                    "max_temperature": payload.max_temperature
                }
            )

        # Recalculate historical records after threshold changes.
        refresh_temperature_alert_history()

        return {
            "status": "success",
            "message": "Temperature thresholds updated successfully.",
            "min_temperature": payload.min_temperature,
            "max_temperature": payload.max_temperature,
            "unit": "°C"
        }

    except SQLAlchemyError:
        LOGGER.exception("Temperature threshold update failed.")
        raise HTTPException(
            status_code=500,
            detail="Unable to update temperature thresholds."
        )


# ==========================================
# 11. REFRESH TEMPERATURE ALERT HISTORY
# ==========================================

@router.post("/temperature/alerts/refresh")
def refresh_temperature_alerts():

    ensure_temperature_tables()

    try:
        refresh_temperature_alert_history()

        return {
            "status": "success",
            "message": "Historical temperature alerts refreshed.",
            "data_source": "historical_dataset",
            "note": "This is not live IoT monitoring."
        }

    except SQLAlchemyError:
        LOGGER.exception("Temperature alert refresh failed.")
        raise HTTPException(
            status_code=500,
            detail="Unable to refresh temperature alerts."
        )


# ==========================================
# 12. TEMPERATURE ALERT HISTORY
# ==========================================

@router.get("/temperature/alerts")
def get_temperature_alerts(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    severity: str = Query(default="All"),
    status: str = Query(default="All")
):

    ensure_temperature_tables()

    if severity not in VALID_SEVERITIES:
        raise HTTPException(
            status_code=400,
            detail="Severity must be All, Critical, or Warning."
        )

    if status not in VALID_STATUSES:
        raise HTTPException(
            status_code=400,
            detail="Status must be All, Open, or Resolved."
        )

    filters = []
    params = {}

    if severity != "All":
        filters.append("severity = :severity")
        params["severity"] = severity

    if status != "All":
        filters.append("status = :status")
        params["status"] = status

    where_clause = (
        "WHERE " + " AND ".join(filters)
        if filters else ""
    )

    count_query = text(f"""
        SELECT COUNT(*)
        FROM dbo.temperature_alerts
        {where_clause}
    """)

    records_query = text(f"""
        SELECT
            alert_id,
            event_time,
            temperature,
            severity,
            message,
            status,
            created_at

        FROM dbo.temperature_alerts

        {where_clause}

        ORDER BY event_time DESC

        OFFSET :offset ROWS
        FETCH NEXT :page_size ROWS ONLY
    """)

    summary_query = text("""
        SELECT
            COUNT(*) AS total_alerts,

            SUM(CASE
                WHEN severity = 'Critical'
                AND status = 'Open'
                THEN 1 ELSE 0
            END) AS open_critical,

            SUM(CASE
                WHEN severity = 'Warning'
                AND status = 'Open'
                THEN 1 ELSE 0
            END) AS open_warning,

            SUM(CASE
                WHEN status = 'Resolved'
                THEN 1 ELSE 0
            END) AS resolved_alerts

        FROM dbo.temperature_alerts
    """)

    params["offset"] = (page - 1) * page_size
    params["page_size"] = page_size

    try:
        with engine.connect() as connection:

            total_records = connection.execute(
                count_query,
                params
            ).scalar_one()

            records = connection.execute(
                records_query,
                params
            ).mappings().all()

            summary = connection.execute(
                summary_query
            ).mappings().one()

        alert_records = [
            {
                "alert_id": row["alert_id"],
                "timestamp": str(row["event_time"]),
                "temperature": float(row["temperature"]),
                "severity": row["severity"],
                "message": row["message"],
                "status": row["status"],
                "created_at": str(row["created_at"])
            }
            for row in records
        ]

        return {
            "status": "success",
            "data_source": "historical_dataset",
            "note": (
                "Alerts are generated by scanning historical shipment records. "
                "They do not represent live vehicle or IoT notifications."
            ),
            "page": page,
            "page_size": page_size,
            "total_records": total_records,
            "total_pages": (
                (total_records + page_size - 1) // page_size
            ),
            "summary": {
                "total_alerts": summary["total_alerts"] or 0,
                "open_critical": summary["open_critical"] or 0,
                "open_warning": summary["open_warning"] or 0,
                "resolved_alerts": summary["resolved_alerts"] or 0
            },
            "alerts": alert_records
        }

    except SQLAlchemyError:
        LOGGER.exception("Temperature alert history query failed.")
        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve temperature alert history."
        )
