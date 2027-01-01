
import { useEffect, useState } from "react";
import axios from "axios";
import L from "leaflet";
import { MapContainer, TileLayer, Marker, Popup } from "react-leaflet";
import "leaflet/dist/leaflet.css";

import {
  PieChart,
  Pie,
  Cell,
  Tooltip,
  ResponsiveContainer,
  Legend,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid
} from "recharts";

import "./App.css";

const API_URL = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";
const COLORS = ["#ef4444", "#f59e0b", "#22c55e"];
const RECORDS_PER_PAGE = 10;

// Explicit marker asset URLs avoid missing default marker images in Vite builds.
const shipmentMarkerIcon = L.icon({
  iconUrl: "https://unpkg.com/leaflet@1.9.4/dist/images/marker-icon.png",
  iconRetinaUrl: "https://unpkg.com/leaflet@1.9.4/dist/images/marker-icon-2x.png",
  shadowUrl: "https://unpkg.com/leaflet@1.9.4/dist/images/marker-shadow.png",
  iconSize: [25, 41],
  iconAnchor: [12, 41],
  popupAnchor: [1, -34],
  shadowSize: [41, 41]
});

function App() {
  const [summary, setSummary] = useState(null);
  const [delay, setDelay] = useState(null);
  const [monthlyTrend, setMonthlyTrend] = useState([]);
  const [riskModelInfo, setRiskModelInfo] = useState(null);
  const [riskInputs, setRiskInputs] = useState({});
  const [riskPrediction, setRiskPrediction] = useState(null);
  const [riskModelLoading, setRiskModelLoading] = useState(true);
  const [riskPredictionLoading, setRiskPredictionLoading] = useState(false);
  const [riskPredictionError, setRiskPredictionError] = useState("");
  const [riskValuesConfirmed, setRiskValuesConfirmed] = useState(false);

  // Anomaly data
  const [anomalies, setAnomalies] = useState([]);
  const [anomalyTotal, setAnomalyTotal] = useState(0);
  const [totalFiltered, setTotalFiltered] = useState(0);
  const [totalPages, setTotalPages] = useState(0);

  // Filters
  const [searchTerm, setSearchTerm] = useState("");
  const [riskFilter, setRiskFilter] = useState("All");
  const [minTemp, setMinTemp] = useState("");
  const [maxTemp, setMaxTemp] = useState("");

  // Server-side pagination
  const [currentPage, setCurrentPage] = useState(1);

  // Loading and errors
  const [loading, setLoading] = useState(true);
  const [anomalyLoading, setAnomalyLoading] = useState(false);
  const [error, setError] = useState("");
  const [anomalyError, setAnomalyError] = useState("");

  // Selected anomaly explanation
  const [selectedExplanation, setSelectedExplanation] = useState(null);
  const [explanationLoading, setExplanationLoading] = useState(false);
  const [explanationError, setExplanationError] = useState("");

  // Selected shipment details
  const [selectedShipment, setSelectedShipment] = useState(null);
  const [shipmentLoading, setShipmentLoading] = useState(false);
  const [shipmentError, setShipmentError] = useState("");

  // Temperature monitoring state
  const [temperatureConfig, setTemperatureConfig] = useState(null);
  const [temperatureAlerts, setTemperatureAlerts] = useState([]);
  const [temperatureSummary, setTemperatureSummary] = useState({
    total_alerts: 0,
    open_critical: 0,
    open_warning: 0,
    resolved_alerts: 0
  });
  const [temperatureSeverity, setTemperatureSeverity] = useState("All");
  const [temperatureStatus, setTemperatureStatus] = useState("All");
  const [temperaturePage, setTemperaturePage] = useState(1);
  const [temperatureTotalPages, setTemperatureTotalPages] = useState(1);
  const [temperatureLoading, setTemperatureLoading] = useState(false);
  const [temperatureRefreshing, setTemperatureRefreshing] = useState(false);
  const [temperatureError, setTemperatureError] = useState("");
  const TEMPERATURE_PAGE_SIZE = 20;

  // Fetch dashboard summary and chart data
  useEffect(() => {
    const fetchDashboardData = async () => {
      try {
        setLoading(true);
        setError("");

        const [
          summaryResponse,
          delayResponse,
          monthlyResponse
        ] = await Promise.all([
          axios.get(`${API_URL}/shipments/summary`, {
            timeout: 10000
          }),
          axios.get(`${API_URL}/shipments/delay-analysis`, {
            timeout: 10000
          }),
          axios.get(`${API_URL}/shipments/monthly-trend`, {
            timeout: 10000
          })
        ]);

        setSummary(summaryResponse.data);
        setDelay(delayResponse.data);
        setMonthlyTrend(monthlyResponse.data.monthly_trend);

      } catch (err) {
        console.error("Dashboard API error:", err);

        if (err.response) {
          setError(
            `Backend error: ${err.response.status} - ${err.response.statusText}`
          );
        } else if (err.request) {
          setError(
            "Cannot connect to backend. Check whether FastAPI is running on port 8000."
          );
        } else {
          setError(err.message);
        }
      } finally {
        setLoading(false);
      }
    };

    fetchDashboardData();
  }, []);

  // Load the model's input schema and training reference values.
  useEffect(() => {
    const fetchRiskModelInfo = async () => {
      try {
        setRiskModelLoading(true);
        const response = await axios.get(`${API_URL}/shipments/risk-model`, {
          timeout: 60000
        });
        setRiskModelInfo(response.data);
        setRiskInputs(Object.fromEntries(
          response.data.features.map((feature) => [
            feature.name,
            String(feature.reference_value)
          ])
        ));
      } catch (err) {
        setRiskPredictionError(
          err.response?.data?.detail ||
          (err.request
            ? "Could not load the risk model. Check the backend and training dataset."
            : err.message)
        );
      } finally {
        setRiskModelLoading(false);
      }
    };

    fetchRiskModelInfo();
  }, []);

  const predictShipmentRisk = async (event) => {
    event.preventDefault();
    try {
      setRiskPredictionLoading(true);
      setRiskPredictionError("");
      const payload = Object.fromEntries(
        Object.entries(riskInputs).map(([name, value]) => [name, Number(value)])
      );
      const response = await axios.post(
        `${API_URL}/shipments/predict-risk`,
        payload,
        { timeout: 30000 }
      );
      setRiskPrediction(response.data);
    } catch (err) {
      setRiskPrediction(null);
      setRiskPredictionError(
        err.response?.data?.detail ||
        (err.request
          ? "Could not connect to the prediction API."
          : err.message)
      );
    } finally {
      setRiskPredictionLoading(false);
    }
  };

  // Fetch anomaly records from backend
  // Pagination and filtering happen on the server
  useEffect(() => {
    const fetchAnomalies = async () => {
      try {
        setAnomalyLoading(true);
        setAnomalyError("");

        const response = await axios.get(
          `${API_URL}/shipments/anomalies`,
          {
            params: {
              page: currentPage,
              page_size: RECORDS_PER_PAGE,
              search: searchTerm.trim(),
              risk: riskFilter,
              min_temp: minTemp === "" ? undefined : Number(minTemp),
              max_temp: maxTemp === "" ? undefined : Number(maxTemp)
            },
            timeout: 15000
          }
        );

        const data = response.data;

        setAnomalies(data.anomalies || []);
        setAnomalyTotal(data.total_anomalies || 0);
        setTotalFiltered(data.total_filtered || 0);
        setTotalPages(data.total_pages || 0);

      } catch (err) {
        console.error("Anomaly API error:", err);

        setAnomalies([]);

        if (err.response) {
          setAnomalyError(
            err.response.data?.detail ||
            `Backend error: ${err.response.status}`
          );
        } else if (err.request) {
          setAnomalyError(
            "Could not retrieve anomaly records. Check the backend connection."
          );
        } else {
          setAnomalyError(err.message);
        }
      } finally {
        setAnomalyLoading(false);
      }
    };

    fetchAnomalies();
  }, [
    currentPage,
    searchTerm,
    riskFilter,
    minTemp,
    maxTemp
  ]);

  // Fetch explanation for one anomaly
  const fetchAnomalyExplanation = async (timestamp) => {
    try {
      setExplanationLoading(true);
      setExplanationError("");
      setSelectedExplanation(null);

      const encodedTimestamp = encodeURIComponent(timestamp);
      const response = await axios.get(
        `${API_URL}/shipments/anomalies/${encodedTimestamp}/explanation`,
        { timeout: 15000 }
      );

      setSelectedExplanation(response.data);
    } catch (err) {
      console.error("Anomaly explanation API error:", err);
      setExplanationError(
        err.response?.data?.detail ||
        (err.request
          ? "Could not connect to the backend. Check whether FastAPI is running."
          : err.message)
      );
    } finally {
      setExplanationLoading(false);
    }
  };

  // Fetch full details for one shipment
  const fetchShipmentDetails = async (timestamp) => {
    try {
      setShipmentLoading(true);
      setShipmentError("");
      setSelectedShipment(null);

      const encodedTimestamp = encodeURIComponent(timestamp);
      const response = await axios.get(
        `${API_URL}/shipments/shipment/${encodedTimestamp}`,
        { timeout: 15000 }
      );

      setSelectedShipment(response.data);
    } catch (err) {
      console.error("Shipment detail API error:", err);
      setShipmentError(
        err.response?.data?.detail ||
        (err.request
          ? "Could not connect to the backend. Check whether FastAPI is running."
          : err.message)
      );
    } finally {
      setShipmentLoading(false);
    }
  };

  // Load temperature thresholds from the backend
  useEffect(() => {
    axios.get(`${API_URL}/shipments/temperature/config`, { timeout: 10000 })
      .then((response) => setTemperatureConfig(response.data.thresholds || response.data))
      .catch((err) => console.error("Temperature config API error:", err));
  }, []);

  // Load historical temperature alerts
  const fetchTemperatureAlerts = async () => {
    try {
      setTemperatureLoading(true);
      setTemperatureError("");
      const response = await axios.get(`${API_URL}/shipments/temperature/alerts`, {
        params: {
          page: temperaturePage,
          page_size: TEMPERATURE_PAGE_SIZE,
          severity: temperatureSeverity,
          status: temperatureStatus
        },
        timeout: 20000
      });
      const data = response.data || {};
      setTemperatureAlerts(data.alerts || data.records || data.data || []);
      setTemperatureSummary(data.summary || {});
      setTemperatureTotalPages(data.total_pages || 1);
    } catch (err) {
      console.error("Temperature alerts API error:", err);
      setTemperatureAlerts([]);
      setTemperatureError(
        err.response?.data?.detail ||
        (err.request ? "Could not retrieve temperature alerts. Check the FastAPI backend." : err.message)
      );
    } finally {
      setTemperatureLoading(false);
    }
  };

  useEffect(() => {
    fetchTemperatureAlerts();
  }, [temperaturePage, temperatureSeverity, temperatureStatus]);

  const refreshTemperatureAlerts = async () => {
    try {
      setTemperatureRefreshing(true);
      setTemperatureError("");
      await axios.post(`${API_URL}/shipments/temperature/alerts/refresh`, {}, { timeout: 30000 });
      setTemperaturePage(1);
      await fetchTemperatureAlerts();
    } catch (err) {
      console.error("Temperature refresh API error:", err);
      setTemperatureError(err.response?.data?.detail || "Could not refresh temperature alerts.");
    } finally {
      setTemperatureRefreshing(false);
    }
  };

  // Clear all filters
  const clearFilters = () => {
    setSearchTerm("");
    setRiskFilter("All");
    setMinTemp("");
    setMaxTemp("");
    setCurrentPage(1);
  };

  // Loading screen
  if (loading) {
    return (
      <div className="message">
        Loading Cold Chain Logistics Dashboard...
      </div>
    );
  }

  // Dashboard error
  if (error) {
    return (
      <div className="message error">
        <h2>Dashboard Connection Error</h2>
        <p>{error}</p>

        <button onClick={() => window.location.reload()}>
          Retry
        </button>
      </div>
    );
  }

  if (!summary || !delay) {
    return (
      <div className="message error">
        Dashboard data is unavailable.
      </div>
    );
  }

  // Risk distribution chart data
  const riskData = [
    { name: "High Risk", value: summary.high_risk },
    { name: "Moderate Risk", value: summary.moderate_risk },
    { name: "Low Risk", value: summary.low_risk }
  ];

  // Monthly trend chart data
  const monthlyChartData = monthlyTrend.map((item) => ({
    ...item,
    monthLabel: `${item.month}/${item.year}`
  }));

  // Anomaly percentage
  const anomalyPercentage =
    summary.total_shipments > 0
      ? ((anomalyTotal / summary.total_shipments) * 100).toFixed(2)
      : "0.00";

  // Pagination display
  const startIndex =
    totalFiltered === 0
      ? 0
      : (currentPage - 1) * RECORDS_PER_PAGE + 1;

  const endIndex = Math.min(
    currentPage * RECORDS_PER_PAGE,
    totalFiltered
  );

  return (
    <div className="dashboard">

      {/* Sidebar */}
      <aside className="sidebar">
        <h2>ColdChain AI</h2>

        <nav>
          <a className="active" href="#dashboard">
            Dashboard
          </a>

          <a href="#risk">
            Risk Analysis
          </a>

          <a href="#predict-risk">
            Predict Shipment Risk
          </a>

          <a href="#delay">
            Delay Analysis
          </a>

          <a href="#monthly">
            Monthly Trends
          </a>

          <a href="#anomalies">
            Anomaly Detection
          </a>
          <a href="#temperature">
            Temperature Monitoring
          </a>
        </nav>

        <p className="sidebar-footer">
          Logistics Intelligence
        </p>
      </aside>

      {/* Main Dashboard */}
      <main className="main-content">

        <header className="topbar">
          <div>
            <h1>Shipment Analytics</h1>
            <p>Cold Chain Logistics Monitoring System</p>
          </div>

          <span className="status">
            ● API Connected
          </span>
        </header>

        {/* KPI Cards */}
        <section className="stats-grid" id="dashboard">

          <div className="stat-card">
            <p>Total Shipments</p>
            <h2>
              {summary.total_shipments.toLocaleString()}
            </h2>
            <span>Historical records</span>
          </div>

          <div className="stat-card">
            <p>High Risk Shipments</p>
            <h2>
              {summary.high_risk.toLocaleString()}
            </h2>
            <span>
              {summary.risk_percentages.high_risk}% of total
            </span>
          </div>

          <div className="stat-card">
            <p>Moderate Risk</p>
            <h2>
              {summary.moderate_risk.toLocaleString()}
            </h2>
            <span>
              {summary.risk_percentages.moderate_risk}% of total
            </span>
          </div>

          <div className="stat-card">
            <p>Average Delay Probability</p>
            <h2>
              {(delay.average_delay_probability * 100).toFixed(2)}%
            </h2>
            <span>Across all records</span>
          </div>

          <div className="stat-card">
            <p>Detected Anomalies</p>
            <h2>
              {anomalyTotal.toLocaleString()}
            </h2>
            <span>
              {anomalyPercentage}% of total shipments
            </span>
          </div>

        </section>

        {/* Risk and Delay Charts */}
        <section className="charts-grid">

          <div className="chart-card" id="risk">
            <h3>Shipment Risk Distribution</h3>

            <ResponsiveContainer width="100%" height={320}>
              <PieChart>
                <Pie
                  data={riskData}
                  dataKey="value"
                  nameKey="name"
                  cx="50%"
                  cy="50%"
                  outerRadius={105}
                  label
                >
                  {riskData.map((entry, index) => (
                    <Cell
                      key={entry.name}
                      fill={COLORS[index]}
                    />
                  ))}
                </Pie>

                <Tooltip />
                <Legend />
              </PieChart>
            </ResponsiveContainer>
          </div>

          <div className="chart-card" id="delay">
            <h3>Delivery Delay Analysis</h3>

            <div className="delay-metrics">

              <div>
                <span>Average ETA Variation</span>
                <h2>{delay.eta_variation.average}</h2>
              </div>

              <div>
                <span>Average Delivery Deviation</span>
                <h2>{delay.delivery_deviation.average}</h2>
              </div>

              <div>
                <span>Minimum ETA Variation</span>
                <h2>{delay.eta_variation.minimum}</h2>
              </div>

              <div>
                <span>Maximum ETA Variation</span>
                <h2>{delay.eta_variation.maximum}</h2>
              </div>

            </div>
          </div>

        </section>

        {/* Predictive Risk */}
        <section className="chart-card risk-prediction-section" id="predict-risk">
          <div className="risk-prediction-header">
            <div>
              <h2>Predict Shipment Risk</h2>
              <p>Estimate risk from current shipment conditions and review the model's strongest input sensitivities.</p>
            </div>
            {riskModelInfo && (
              <span className="model-metric">
                Holdout F1: {(riskModelInfo.holdout_metrics.macro_f1 * 100).toFixed(1)}%
                {" · "}
                Majority baseline: {(riskModelInfo.holdout_metrics.majority_baseline_macro_f1 * 100).toFixed(1)}%
              </span>
            )}
          </div>

          <p className="risk-model-warning">
            {riskModelInfo?.warning || "Predictions are estimates from historical data, not live carrier or sensor signals."}
            {riskModelInfo && !riskModelInfo.probabilities_calibrated && " Class probabilities are uncalibrated model scores."}
            {riskModelInfo && (
              <> Chronological holdout: {riskModelInfo.holdout_rows.toLocaleString()} later records.</>
            )}
          </p>

          {riskModelLoading ? (
            <p className="risk-prediction-message">Loading model and input schema…</p>
          ) : riskModelInfo ? (
            <form className="risk-prediction-form" onSubmit={predictShipmentRisk}>
              <div className="risk-input-grid">
                {riskModelInfo.features.map((feature) => (
                  <label key={feature.name} className="risk-input-field">
                    <span>{feature.label}</span>
                    <small>{feature.unit}</small>
                    <input
                      type="number"
                      name={feature.name}
                      min={feature.minimum}
                      max={feature.maximum}
                      step="any"
                      required
                      value={riskInputs[feature.name] ?? ""}
                      onChange={(event) => {
                        setRiskInputs((current) => ({
                          ...current,
                          [feature.name]: event.target.value
                        }));
                        setRiskValuesConfirmed(false);
                        setRiskPrediction(null);
                      }}
                    />
                  </label>
                ))}
              </div>

              <div className="risk-form-actions">
                <p>Inputs start at historical training medians. Replace them with current shipment measurements; do not treat the prefilled values as an assessment.</p>
                <button type="submit" disabled={riskPredictionLoading || !riskValuesConfirmed}>
                  {riskPredictionLoading ? "Assessing…" : "Predict Risk"}
                </button>
              </div>

              <label className="risk-confirmation">
                <input
                  type="checkbox"
                  checked={riskValuesConfirmed}
                  onChange={(event) => setRiskValuesConfirmed(event.target.checked)}
                />
                I confirm these values reflect the shipment being assessed.
              </label>
            </form>
          ) : null}

          {riskPredictionError && (
            <p className="risk-prediction-message error" role="alert">{riskPredictionError}</p>
          )}

          {riskPrediction && (
            <div className="risk-prediction-result" aria-live="polite">
              <div className="risk-result-heading">
                <h3>Prediction</h3>
                <span className={`risk-badge ${
                  riskPrediction.predicted_risk === "High Risk"
                    ? "high"
                    : riskPrediction.predicted_risk === "Moderate Risk"
                    ? "moderate"
                    : "low"
                }`}>
                  {riskPrediction.predicted_risk}
                </span>
              </div>

              <div className="risk-probabilities">
                {Object.entries(riskPrediction.probabilities).map(([label, value]) => (
                  <div className="risk-probability" key={label}>
                    <div><span>{label}</span><strong>{(value * 100).toFixed(1)}%</strong></div>
                    <div className="risk-probability-track">
                      <span
                        className={`risk-probability-fill ${
                          label === "High Risk" ? "high" : label === "Moderate Risk" ? "moderate" : "low"
                        }`}
                        style={{ width: `${value * 100}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>

              <h4>Largest input sensitivities</h4>
              <p className="risk-explanation-method">{riskPrediction.explanation_method}</p>
              <ul className="risk-explanation-list">
                {riskPrediction.explanations.map((item) => (
                  <li key={item.feature}>
                    <strong>{item.label}</strong>: changing from reference {Number(item.reference_value).toFixed(2)} to {Number(item.value).toFixed(2)} {item.probability_change >= 0 ? "increased" : "decreased"} the predicted-class probability by {Math.abs(item.probability_change * 100).toFixed(1)} percentage points.
                  </li>
                ))}
              </ul>

              {riskPrediction.out_of_training_range_features.length > 0 && (
                <p className="risk-range-warning">
                  Outside the training data range: {riskPrediction.out_of_training_range_features.join(", ")}. Treat this estimate with extra caution.
                </p>
              )}

              <p className="risk-evaluation-note">
                Holdout macro-F1: {(riskPrediction.model.holdout_metrics.macro_f1 * 100).toFixed(1)}% ·
                balanced accuracy: {(riskPrediction.model.holdout_metrics.balanced_accuracy * 100).toFixed(1)}%.
                Majority-baseline macro-F1: {(riskPrediction.model.holdout_metrics.majority_baseline_macro_f1 * 100).toFixed(1)}%.
                Probabilities are uncalibrated; these are historical offline metrics, not a guarantee of live performance.
              </p>
            </div>
          )}
        </section>

        {/* Monthly Shipment Trend */}
        <section className="chart-card monthly-chart" id="monthly">

          <h3>Monthly Shipment Trends</h3>

          <p>
            Monthly comparison of high, moderate and low-risk shipments
          </p>

          {monthlyChartData.length > 0 ? (
            <ResponsiveContainer width="100%" height={380}>
              <BarChart
                data={monthlyChartData}
                margin={{
                  top: 20,
                  right: 20,
                  left: 10,
                  bottom: 60
                }}
              >
                <CartesianGrid strokeDasharray="3 3" />

                <XAxis
                  dataKey="monthLabel"
                  angle={-45}
                  textAnchor="end"
                  height={80}
                  interval={2}
                />

                <YAxis />
                <Tooltip />
                <Legend />

                <Bar
                  dataKey="high_risk"
                  name="High Risk"
                  fill="#ef4444"
                />

                <Bar
                  dataKey="moderate_risk"
                  name="Moderate Risk"
                  fill="#f59e0b"
                />

                <Bar
                  dataKey="low_risk"
                  name="Low Risk"
                  fill="#22c55e"
                />

              </BarChart>
            </ResponsiveContainer>
          ) : (
            <p>No monthly trend data available.</p>
          )}

        </section>

        {/* Temperature Monitoring */}
        <section className="temperature-section" id="temperature">
          <div className="temperature-header">
            <div>
              <h2>Temperature Monitoring</h2>
              <p>Temperature excursions identified from shipment history</p>
            </div>
            <div className="temperature-actions">
              <button type="button" onClick={refreshTemperatureAlerts}
                disabled={temperatureRefreshing || temperatureLoading}>
                {temperatureRefreshing ? "Refreshing..." : "Refresh Alerts"}
              </button>
            </div>
          </div>

          <div className="temperature-config">
            <div>
              <strong>Configured temperature range</strong>
              <p>{temperatureConfig
                ? `${temperatureConfig.min_temperature}°C to ${temperatureConfig.max_temperature}°C`
                : "Loading configured limits..."}</p>
            </div>
            <span>{temperatureConfig?.unit || "°C"} · Demo thresholds</span>
          </div>

          <div className="temperature-grid">
            <div className="temperature-card critical">
              <span>Open Critical</span>
              <h2>{Number(temperatureSummary.open_critical || 0).toLocaleString()}</h2>
            </div>
            <div className="temperature-card warning">
              <span>Open Warning</span>
              <h2>{Number(temperatureSummary.open_warning || 0).toLocaleString()}</h2>
            </div>
            <div className="temperature-card resolved">
              <span>Resolved Alerts</span>
              <h2>{Number(temperatureSummary.resolved_alerts || 0).toLocaleString()}</h2>
            </div>
            <div className="temperature-card">
              <span>Total Alerts</span>
              <h2>{Number(temperatureSummary.total_alerts || 0).toLocaleString()}</h2>
            </div>
          </div>

          <div className="temperature-panel">
            <div className="temperature-filters">
              <select value={temperatureSeverity} onChange={(event) => {
                setTemperatureSeverity(event.target.value);
                setTemperaturePage(1);
              }}>
                <option value="All">All severities</option>
                <option value="Critical">Critical</option>
                <option value="Warning">Warning</option>
              </select>
              <select value={temperatureStatus} onChange={(event) => {
                setTemperatureStatus(event.target.value);
                setTemperaturePage(1);
              }}>
                <option value="All">All statuses</option>
                <option value="Open">Open</option>
                <option value="Resolved">Resolved</option>
              </select>
            </div>

            {temperatureError && <p className="temperature-note" role="alert">{temperatureError}</p>}

            <div className="table-container">
              <table>
                <thead>
                  <tr>
                    <th>Timestamp</th><th>Temperature</th><th>Severity</th><th>Alert</th><th>Status</th>
                  </tr>
                </thead>
                <tbody>
                  {temperatureLoading ? (
                    <tr><td colSpan="5" className="no-results">Loading temperature alerts...</td></tr>
                  ) : temperatureAlerts.length === 0 ? (
                    <tr><td colSpan="5" className="no-results">
                      {temperatureError ? "Temperature alerts could not be loaded." : "No temperature alerts found."}
                    </td></tr>
                  ) : temperatureAlerts.map((alert, index) => (
                    <tr key={alert.alert_id || `${alert.timestamp}-${index}`}>
                      <td>{alert.timestamp || "—"}</td>
                      <td>{Number.isFinite(Number(alert.temperature))
                        ? `${Number(alert.temperature).toFixed(2)} °C` : "—"}</td>
                      <td><span className={`temperature-severity ${(alert.severity || "").toLowerCase()}`}>
                        {alert.severity || "—"}</span></td>
                      <td>{alert.message || "Temperature threshold exceeded"}</td>
                      <td>{alert.status || "—"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="pagination">
              <p>Page {temperaturePage} of {Math.max(temperatureTotalPages, 1)}</p>
              <div className="pagination-buttons">
                <button type="button" disabled={temperaturePage <= 1 || temperatureLoading}
                  onClick={() => setTemperaturePage((page) => Math.max(1, page - 1))}>Previous</button>
                <button type="button" disabled={temperaturePage >= temperatureTotalPages || temperatureLoading}
                  onClick={() => setTemperaturePage((page) => page + 1)}>Next</button>
              </div>
            </div>
          </div>

          <p className="temperature-note">
            These alerts are generated from historical shipment records. They are not live
            vehicle or IoT notifications. Confirm the correct limits for each cargo type
            before operational use.
          </p>
        </section>

        {/* Anomaly Detection Section */}
        <section className="chart-card anomaly-section" id="anomalies">

          <h3>Unusual Shipment Detection</h3>

          <p>
            Unusual shipments identified using the Isolation Forest algorithm.
          </p>

          {/* Anomaly Summary */}
          <div className="anomaly-summary">

            <div>
              <span>Total Detected Anomalies</span>
              <h2>{anomalyTotal.toLocaleString()}</h2>
            </div>

            <div>
              <span>Filtered Records</span>
              <h2>{totalFiltered.toLocaleString()}</h2>
            </div>

            <div>
              <span>Records Per Page</span>
              <h2>{RECORDS_PER_PAGE}</h2>
            </div>

          </div>

          {/* Filters */}
          <div className="anomaly-filters">

            <input
              type="text"
              placeholder="Search by timestamp..."
              value={searchTerm}
              onChange={(e) => {
                setSearchTerm(e.target.value);
                setCurrentPage(1);
              }}
            />

            <select
              value={riskFilter}
              onChange={(e) => {
                setRiskFilter(e.target.value);
                setCurrentPage(1);
              }}
            >
              <option value="All">All Risk Levels</option>
              <option value="High Risk">High Risk</option>
              <option value="Moderate Risk">Moderate Risk</option>
              <option value="Low Risk">Low Risk</option>
            </select>

            <input
              type="number"
              placeholder="Minimum temperature °C"
              value={minTemp}
              onChange={(e) => {
                setMinTemp(e.target.value);
                setCurrentPage(1);
              }}
            />

            <input
              type="number"
              placeholder="Maximum temperature °C"
              value={maxTemp}
              onChange={(e) => {
                setMaxTemp(e.target.value);
                setCurrentPage(1);
              }}
            />

            <button onClick={clearFilters}>
              Clear Filters
            </button>

          </div>

          {/* Anomaly Table */}
          <div className="table-container">

            <table>
              <thead>
                <tr>
                  <th>Timestamp</th>
                  <th>Temperature</th>
                  <th>Fuel Consumption</th>
                  <th>Traffic</th>
                  <th>Risk Classification</th>
                  <th>Anomaly Score</th>
                  <th>Explanation</th>
                  <th>Shipment Details</th>
                </tr>
              </thead>

              <tbody>

                {anomalyLoading ? (
                  <tr>
                    <td colSpan="8" className="no-results">
                      Loading anomaly records...
                    </td>
                  </tr>
                ) : anomalyError ? (
                  <tr>
                    <td colSpan="8" className="no-results">
                      {anomalyError}
                    </td>
                  </tr>
                ) : (
                  <>
                    {anomalies.map((item, index) => (
                      <tr key={`${item.timestamp}-${index}`}>

                        <td>{item.timestamp}</td>

                        <td>
                          {Number(item.iot_temperature).toFixed(2)} °C
                        </td>

                        <td>
                          {Number(item.fuel_consumption_rate).toFixed(2)}
                        </td>

                        <td>
                          {Number(item.traffic_congestion_level).toFixed(2)}
                        </td>

                        <td>
                          <span
                            className={`risk-badge ${
                              item.risk_classification === "High Risk"
                                ? "high"
                                : item.risk_classification === "Moderate Risk"
                                ? "moderate"
                                : "low"
                            }`}
                          >
                            {item.risk_classification}
                          </span>
                        </td>

                        <td>
                          {Number(item.anomaly_score).toFixed(5)}
                        </td>

                        <td>
                          <button
                            type="button"
                            onClick={() => fetchAnomalyExplanation(item.timestamp)}
                            disabled={explanationLoading}
                          >
                            View Explanation
                          </button>
                        </td>

                        <td>
                          <button
                            type="button"
                            onClick={() => fetchShipmentDetails(item.timestamp)}
                            disabled={shipmentLoading}
                          >
                            View Shipment
                          </button>
                        </td>

                      </tr>
                    ))}

                    {anomalies.length === 0 && (
                      <tr>
                        <td colSpan="8" className="no-results">
                          No anomalies match your filters.
                        </td>
                      </tr>
                    )}
                  </>
                )}

              </tbody>
            </table>

          </div>

          {/* Server-side Pagination */}
          <div className="pagination">

            <p>
              Showing {startIndex} - {endIndex} of{" "}
              {totalFiltered.toLocaleString()} filtered records
            </p>

            <div className="pagination-buttons">

              <button
                disabled={currentPage <= 1 || anomalyLoading}
                onClick={() => {
                  setCurrentPage((page) => Math.max(1, page - 1));
                }}
              >
                Previous
              </button>

              <span>
                Page {currentPage} of {Math.max(totalPages, 1)}
              </span>

              <button
                disabled={
                  currentPage >= totalPages ||
                  totalPages === 0 ||
                  anomalyLoading
                }
                onClick={() => {
                  setCurrentPage((page) => page + 1);
                }}
              >
                Next
              </button>

            </div>

          </div>

          <p className="anomaly-note">
            Note: A lower (more negative) anomaly score indicates
            a more unusual record. An anomaly is not necessarily
            a confirmed shipment failure. Filters and pagination
            are processed by the FastAPI backend.
          </p>

        </section>

        {/* Anomaly Explanation Modal */}
        {(explanationLoading || explanationError || selectedExplanation) && (
          <div
            role="presentation"
            onClick={() => {
              if (!explanationLoading) {
                setSelectedExplanation(null);
                setExplanationError("");
              }
            }}
            style={{
              position: "fixed",
              inset: 0,
              background: "rgba(15, 23, 42, 0.65)",
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              padding: "20px",
              zIndex: 1000,
              overflowY: "auto"
            }}
          >
            <div
              role="dialog"
              aria-modal="true"
              aria-labelledby="explanation-title"
              onClick={(event) => event.stopPropagation()}
              style={{
                background: "#ffffff",
                color: "#1f2937",
                width: "100%",
                maxWidth: "720px",
                maxHeight: "85vh",
                overflowY: "auto",
                borderRadius: "12px",
                padding: "24px",
                boxShadow: "0 20px 50px rgba(0,0,0,0.25)"
              }}
            >
              <div style={{
                display: "flex",
                justifyContent: "space-between",
                alignItems: "center",
                gap: "16px",
                marginBottom: "18px"
              }}>
                <h2 id="explanation-title" style={{ margin: 0 }}>
                  Anomaly Explanation
                </h2>
                <button
                  type="button"
                  onClick={() => {
                    setSelectedExplanation(null);
                    setExplanationError("");
                  }}
                  disabled={explanationLoading}
                  aria-label="Close explanation"
                >
                  Close
                </button>
              </div>

              {explanationLoading && <p>Loading anomaly explanation...</p>}

              {explanationError && (
                <p role="alert" style={{ color: "#dc2626" }}>
                  {explanationError}
                </p>
              )}

              {selectedExplanation && (
                <>
                  <p>
                    <strong>Timestamp:</strong>{" "}
                    {selectedExplanation.timestamp}
                  </p>
                  <p>
                    <strong>Anomaly score:</strong>{" "}
                    {Number(selectedExplanation.anomaly_score).toFixed(5)}
                  </p>

                  <div style={{
                    background: "#f3f4f6",
                    borderRadius: "8px",
                    padding: "16px",
                    margin: "16px 0"
                  }}>
                    <strong>Why was this shipment flagged?</strong>
                    <p style={{ marginBottom: 0 }}>
                      {selectedExplanation.explanation}
                    </p>
                  </div>

                  <h3>Top unusual features</h3>
                  {selectedExplanation.top_features?.length > 0 ? (
                    <div style={{
                      display: "grid",
                      gridTemplateColumns: "repeat(auto-fit, minmax(190px, 1fr))",
                      gap: "12px"
                    }}>
                      {selectedExplanation.top_features.map((feature) => (
                        <div
                          key={feature.feature}
                          style={{
                            border: "1px solid #e5e7eb",
                            borderRadius: "8px",
                            padding: "14px"
                          }}
                        >
                          <strong>{feature.label}</strong>
                          <p>Observed: {Number(feature.value).toFixed(3)}</p>
                          <p>
                            Normal average:{" "}
                            {Number(feature.normal_average).toFixed(3)}
                          </p>
                          <p>
                            Deviation:{" "}
                            {Number(feature.absolute_deviation).toFixed(2)} SD{" "}
                            {feature.direction}
                          </p>
                        </div>
                      ))}
                    </div>
                  ) : (
                    <p>No feature details are available for this anomaly.</p>
                  )}

                  <p style={{
                    color: "#6b7280",
                    fontSize: "13px",
                    marginTop: "18px"
                  }}>
                    These values describe statistical deviations from normal
                    records. They do not prove the cause of a shipment failure.
                  </p>
                </>
              )}
            </div>
          </div>
        )}

        {/* Shipment Details Modal */}
        {(shipmentLoading || shipmentError || selectedShipment) && (
          <div
            role="presentation"
            onClick={() => {
              if (!shipmentLoading) {
                setSelectedShipment(null);
                setShipmentError("");
              }
            }}
            style={{
              position: "fixed",
              inset: 0,
              background: "rgba(15, 23, 42, 0.65)",
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              padding: "clamp(8px, 2vw, 20px)",
              zIndex: 1100,
              overflowY: "auto",
              overflowX: "hidden"
            }}
          >
            <div
              role="dialog"
              aria-modal="true"
              aria-labelledby="shipment-details-title"
              onClick={(event) => event.stopPropagation()}
              style={{
                background: "#ffffff",
                color: "#1f2937",
                width: "100%",
                maxWidth: "900px",
                maxHeight: "88vh",
                overflowY: "auto",
                overflowX: "hidden",
                boxSizing: "border-box",
                borderRadius: "14px",
                padding: "clamp(18px, 3vw, 30px)",
                boxShadow: "0 20px 50px rgba(0,0,0,0.25)"
              }}
            >
              <div style={{
                display: "flex",
                justifyContent: "space-between",
                alignItems: "center",
                gap: "16px",
                marginBottom: "18px"
              }}>
                <h2 id="shipment-details-title" style={{ margin: 0 }}>
                  Shipment Details
                </h2>
                <button
                  type="button"
                  onClick={() => {
                    setSelectedShipment(null);
                    setShipmentError("");
                  }}
                  disabled={shipmentLoading}
                  aria-label="Close shipment details"
                >
                  Close
                </button>
              </div>

              {shipmentLoading && <p>Loading shipment details...</p>}

              {shipmentError && (
                <p role="alert" style={{ color: "#dc2626" }}>
                  {shipmentError}
                </p>
              )}

              {selectedShipment && (() => {
                const shipment = selectedShipment.shipment;
                const anomaly = selectedShipment.anomaly;
                const ai = selectedShipment.ai_explanation;

                return (
                  <>
                    <p>
                      <strong>Timestamp:</strong> {shipment.timestamp}
                    </p>

                    <div style={{
                      display: "grid",
                      gridTemplateColumns: "repeat(auto-fit, minmax(min(100%, 190px), 1fr))",
                      alignItems: "stretch",
                      gap: "12px",
                      margin: "16px 0"
                    }}>
                      <div style={{
                        border: "1px solid #e5e7eb",
                        borderRadius: "8px",
                        padding: "14px"
                      }}>
                        <strong>Risk Classification</strong>
                        <h3 style={{ marginBottom: 0 }}>
                          {shipment.risk_classification}
                        </h3>
                      </div>

                      <div style={{
                        border: "1px solid #e5e7eb",
                        borderRadius: "8px",
                        padding: "14px"
                      }}>
                        <strong>Temperature</strong>
                        <h3 style={{ marginBottom: 0 }}>
                          {Number(shipment.temperature).toFixed(2)} °C
                        </h3>
                      </div>

                      <div style={{
                        border: "1px solid #e5e7eb",
                        borderRadius: "8px",
                        padding: "14px"
                      }}>
                        <strong>Delay Probability</strong>
                        <h3 style={{ marginBottom: 0 }}>
                          {(Number(shipment.delay_probability) * 100).toFixed(2)}%
                        </h3>
                      </div>

                      <div style={{
                        border: "1px solid #e5e7eb",
                        borderRadius: "8px",
                        padding: "14px"
                      }}>
                        <strong>Anomaly Status</strong>
                        <h3 style={{ marginBottom: 0 }}>
                          {anomaly.is_anomaly ? "Flagged as unusual" : "Not flagged"}
                        </h3>
                        {anomaly.anomaly_score !== null && (
                          <p style={{ marginBottom: 0 }}>
                            Score: {Number(anomaly.anomaly_score).toFixed(5)}
                          </p>
                        )}
                      </div>
                    </div>

                    <h3>Shipment Information</h3>
                    <div style={{
                      display: "grid",
                      gridTemplateColumns: "repeat(auto-fit, minmax(min(100%, 260px), 1fr))",
                      columnGap: "22px",
                      rowGap: "4px"
                    }}>
                      <p style={{ overflowWrap: "anywhere", margin: "7px 0" }}>
                        <strong>GPS Latitude:</strong>{" "}
                        {Number(shipment.location.latitude).toFixed(6)}
                      </p>
                      <p style={{ overflowWrap: "anywhere", margin: "7px 0" }}>
                        <strong>GPS Longitude:</strong>{" "}
                        {Number(shipment.location.longitude).toFixed(6)}
                      </p>
                      <p style={{ overflowWrap: "anywhere", margin: "7px 0" }}>
                        <strong>Fuel Consumption:</strong>{" "}
                        {Number(shipment.fuel_consumption_rate).toFixed(2)}
                      </p>
                      <p style={{ overflowWrap: "anywhere", margin: "7px 0" }}>
                        <strong>Traffic Congestion:</strong>{" "}
                        {Number(shipment.traffic_congestion_level).toFixed(2)}
                      </p>
                      <p style={{ overflowWrap: "anywhere", margin: "7px 0" }}>
                        <strong>Cargo Condition:</strong>{" "}
                        {Number(shipment.cargo_condition_status).toFixed(3)}
                      </p>
                      <p style={{ overflowWrap: "anywhere", margin: "7px 0" }}>
                        <strong>ETA Variation:</strong>{" "}
                        {Number(shipment.eta_variation_hours).toFixed(2)} hours
                      </p>
                      <p style={{ overflowWrap: "anywhere", margin: "7px 0" }}>
                        <strong>Delivery Time Deviation:</strong>{" "}
                        {Number(shipment.delivery_time_deviation).toFixed(2)}
                      </p>
                    </div>

                    <h3>Shipment GPS Location</h3>
                    <div style={{
                      width: "100%",
                      height: "340px",
                      border: "1px solid #d1d5db",
                      borderRadius: "10px",
                      overflow: "hidden",
                      margin: "12px 0 22px",
                      position: "relative",
                      zIndex: 0
                    }}>
                      <MapContainer
                        key={shipment.timestamp}
                        center={[
                          Number(shipment.location.latitude),
                          Number(shipment.location.longitude)
                        ]}
                        zoom={13}
                        scrollWheelZoom={true}
                        style={{
                          width: "100%",
                          height: "100%"
                        }}
                      >
                        <TileLayer
                          attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
                          url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
                        />
                        <Marker
                          position={[
                            Number(shipment.location.latitude),
                            Number(shipment.location.longitude)
                          ]}
                          icon={shipmentMarkerIcon}
                        >
                          <Popup>
                            <strong>Shipment location</strong>
                            <br />
                            {shipment.timestamp}
                            <br />
                            Temperature: {Number(shipment.temperature).toFixed(2)} °C
                            <br />
                            Risk: {shipment.risk_classification}
                          </Popup>
                        </Marker>
                      </MapContainer>
                    </div>
                    <p style={{
                      color: "#6b7280",
                      fontSize: "13px",
                      marginTop: "-12px",
                      marginBottom: "20px"
                    }}>
                      Map marker shows the GPS coordinates recorded for this shipment.
                      It does not represent a live vehicle position or a travelled route.
                    </p>

                    <h3>AI Anomaly Explanation</h3>
                    {ai.explanation ? (
                      <>
                        <div style={{
                          background: "#f3f4f6",
                          borderRadius: "8px",
                          padding: "16px"
                        }}>
                          {ai.explanation}
                        </div>

                        <h4>Top Unusual Features</h4>
                        {ai.top_features?.length > 0 ? (
                          <div style={{
                            display: "grid",
                            gridTemplateColumns: "repeat(auto-fit, minmax(min(100%, 190px), 1fr))",
                            gap: "12px",
                            minWidth: 0
                          }}>
                            {ai.top_features.map((feature) => (
                              <div
                                key={feature.feature}
                                style={{
                                  border: "1px solid #e5e7eb",
                                  borderRadius: "8px",
                                  padding: "14px",
                                  minWidth: 0,
                                  overflowWrap: "anywhere"
                                }}
                              >
                                <strong>{feature.label}</strong>
                                <p>
                                  Observed: {Number(feature.value).toFixed(3)}
                                </p>
                                <p>
                                  Normal average:{" "}
                                  {Number(feature.normal_average).toFixed(3)}
                                </p>
                                <p>
                                  Deviation:{" "}
                                  {Number(feature.absolute_deviation).toFixed(2)} SD{" "}
                                  {feature.direction}
                                </p>
                              </div>
                            ))}
                          </div>
                        ) : (
                          <p>No feature details are available.</p>
                        )}
                      </>
                    ) : (
                      <p>No AI anomaly explanation is available for this shipment.</p>
                    )}

                    <p style={{
                      color: "#6b7280",
                      fontSize: "13px",
                      marginTop: "18px"
                    }}>
                      An anomaly is a statistically unusual record, not proof of a
                      confirmed shipment failure. Temperature limits should be
                      evaluated against the requirements for the cargo being carried.
                    </p>
                  </>
                );
              })()}
            </div>
          </div>
        )}

        <footer>
          Cold Chain Logistics AI Assistant |
          Powered by FastAPI, React, SQL Server and Scikit-learn
        </footer>

      </main>
    </div>
  );
}

export default App;





