USE ColdChain;
GO
DROP TABLE IF EXISTS dbo.supply_chain;
GO
CREATE TABLE dbo.supply_chain (
    event_time DATETIME2 NULL,
    vehicle_gps_latitude FLOAT NULL,
    vehicle_gps_longitude FLOAT NULL,
    fuel_consumption_rate FLOAT NULL,
    eta_variation_hours FLOAT NULL,
    traffic_congestion_level FLOAT NULL,
    warehouse_inventory_level FLOAT NULL,
    loading_unloading_time FLOAT NULL,
    handling_equipment_availability FLOAT NULL,
    order_fulfillment_status FLOAT NULL,
    weather_condition_severity FLOAT NULL,
    port_congestion_level FLOAT NULL,
    shipping_costs FLOAT NULL,
    supplier_reliability_score FLOAT NULL,
    lead_time_days FLOAT NULL,
    historical_demand FLOAT NULL,
    iot_temperature FLOAT NULL,
    cargo_condition_status FLOAT NULL,
    route_risk_level FLOAT NULL,
    customs_clearance_time FLOAT NULL,
    driver_behavior_score FLOAT NULL,
    fatigue_monitoring_score FLOAT NULL,
    disruption_likelihood_score FLOAT NULL,
    delay_probability FLOAT NULL,
    risk_classification VARCHAR(30) NULL,
    delivery_time_deviation FLOAT NULL
);
GO
BULK INSERT dbo.supply_chain
FROM '/var/opt/mssql/data/supply_chain.csv'
WITH (FIRSTROW = 2, FIELDTERMINATOR = ',', ROWTERMINATOR = '0x0a', TABLOCK);
GO
SELECT COUNT(*) AS total_rows FROM dbo.supply_chain;
SELECT TOP 5 * FROM dbo.supply_chain;