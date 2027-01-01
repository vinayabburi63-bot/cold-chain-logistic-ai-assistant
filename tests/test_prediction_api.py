import os
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
import joblib

from backend.main import app
from ml.risk_model import DATASET_PATH, train_model


class HealthApiTests(unittest.TestCase):
    def test_liveness_is_available_without_sql_configuration(self):
        database_keys = (
            "SQL_SERVER_USER",
            "SQL_SERVER_PASSWORD",
            "SQL_SERVER_HOST",
            "SQL_SERVER_DB",
        )
        with patch.dict(os.environ, {key: "" for key in database_keys}):
            response = TestClient(app).get("/health")
            database_response = TestClient(app).get("/health/database")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "healthy")
        self.assertEqual(database_response.status_code, 503)
        self.assertEqual(database_response.json()["status"], "not_configured")


class PredictionApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.bundle = train_model(DATASET_PATH)
        cls.payload = dict(cls.bundle["metadata"]["training_medians"])

    @patch("backend.routes.prediction.get_model_bundle")
    def test_predict_endpoint_returns_explanation_and_probabilities(self, get_bundle):
        get_bundle.return_value = self.bundle

        response = self.client.post("/shipments/predict-risk", json=self.payload)

        self.assertEqual(response.status_code, 200)
        self.assertIn("predicted_risk", response.json())
        self.assertEqual(len(response.json()["explanations"]), 5)

    def test_predict_endpoint_rejects_invalid_ranges_and_extra_fields(self):
        invalid_range = dict(self.payload, traffic_congestion_level=11)
        response = self.client.post("/shipments/predict-risk", json=invalid_range)
        self.assertEqual(response.status_code, 422)

        extra_field = dict(self.payload, disruption_likelihood_score=0.99)
        response = self.client.post("/shipments/predict-risk", json=extra_field)
        self.assertEqual(response.status_code, 422)

        non_finite = dict(self.payload, lead_time_days=float("nan"))
        response = self.client.post(
            "/shipments/predict-risk",
            content=json.dumps(non_finite, allow_nan=True),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(response.status_code, 422)
        self.assertNotIn("input", response.json()["detail"][0])

    def test_model_info_and_prediction_load_a_current_artifact(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            artifact_path = Path(temporary_directory) / "risk-model.joblib"
            joblib.dump(self.bundle, artifact_path)
            with patch.dict(os.environ, {
                "RISK_MODEL_PATH": str(artifact_path),
                "RISK_DATASET_PATH": str(DATASET_PATH),
            }):
                model_info = self.client.get("/shipments/risk-model")
                prediction = self.client.post(
                    "/shipments/predict-risk",
                    json=self.payload,
                )

        self.assertEqual(model_info.status_code, 200)
        self.assertEqual(prediction.status_code, 200)
        self.assertIn(
            "majority_baseline_macro_f1",
            model_info.json()["holdout_metrics"],
        )
        self.assertIn("probabilities", prediction.json())


if __name__ == "__main__":
    unittest.main()
