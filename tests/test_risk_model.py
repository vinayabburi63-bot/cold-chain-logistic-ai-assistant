import unittest
from pathlib import Path

from backend.data_validation import validate_shipment_dataset
from ml.risk_model import (
    DATASET_PATH,
    RISK_FEATURES,
    RISK_LABELS,
    _chronological_holdout,
    predict_risk,
    train_model,
)
import pandas as pd


class ShipmentDatasetValidationTests(unittest.TestCase):
    def test_validates_bundled_dataset_and_rejects_missing_schema(self):
        dataframe = pd.read_csv(DATASET_PATH)
        validated = validate_shipment_dataset(dataframe)
        self.assertEqual(len(validated), len(dataframe))

        with self.assertRaisesRegex(ValueError, "missing columns"):
            validate_shipment_dataset(dataframe.drop(columns=["risk_classification"]))

    def test_rejects_non_finite_numeric_values(self):
        dataframe = pd.read_csv(DATASET_PATH, nrows=1)
        dataframe.loc[0, "shipping_costs"] = float("inf")

        with self.assertRaisesRegex(ValueError, "non-finite"):
            validate_shipment_dataset(dataframe)


class ShipmentRiskModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = train_model(Path(DATASET_PATH))

    def test_training_uses_later_chronological_holdout_and_excludes_leaks(self):
        metadata = self.bundle["metadata"]
        dataset_rows = len(pd.read_csv(DATASET_PATH))
        self.assertEqual(metadata["holdout_rows"], int(dataset_rows * 0.2))
        self.assertLess(
            metadata["training_window"][1],
            metadata["holdout_window"][0],
        )
        self.assertEqual(metadata["feature_columns"], list(RISK_FEATURES))
        self.assertNotIn("disruption_likelihood_score", RISK_FEATURES)
        self.assertIn("disruption_likelihood_score", metadata["excluded_columns"])
        self.assertIn("macro_f1", metadata["holdout_metrics"])
        self.assertIn("balanced_accuracy", metadata["holdout_metrics"])
        self.assertIn("majority_baseline_macro_f1", metadata["holdout_metrics"])

    def test_equal_timestamps_stay_together_across_the_holdout(self):
        dataframe = pd.DataFrame({
            "timestamp": pd.to_datetime([
                "2024-01-01", "2024-01-01", "2024-01-02",
                "2024-01-02", "2024-01-03",
            ])
        })

        training, holdout = _chronological_holdout(dataframe)

        self.assertLess(training["timestamp"].max(), holdout["timestamp"].min())
        self.assertEqual(len(training) + len(holdout), len(dataframe))
        self.assertTrue(set(training["timestamp"]).isdisjoint(set(holdout["timestamp"])))

    def test_prediction_returns_probabilities_and_local_sensitivities(self):
        metadata = self.bundle["metadata"]
        features = dict(metadata["training_medians"])
        features["vehicle_gps_latitude"] = 80

        result = predict_risk(features, self.bundle)

        self.assertIn(result["predicted_risk"], RISK_LABELS)
        self.assertEqual(set(result["probabilities"]), set(RISK_LABELS))
        self.assertAlmostEqual(sum(result["probabilities"].values()), 1.0, places=6)
        self.assertEqual(len(result["explanations"]), 5)
        self.assertIn(
            "vehicle_gps_latitude",
            result["out_of_training_range_features"],
        )
        self.assertIn("not a causal explanation", result["explanation_method"])


if __name__ == "__main__":
    unittest.main()
