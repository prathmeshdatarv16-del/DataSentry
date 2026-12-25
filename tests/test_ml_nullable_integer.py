"""Regression coverage for median imputation of nullable numeric columns."""

import unittest
from unittest.mock import patch

import pandas as pd
from sklearn.preprocessing import StandardScaler

from datasentry.core import ml_anomaly


class TestNullableIntegerAnomalyDetection(unittest.TestCase):
    def exercise(self, dtype, values, expected_median):
        df = pd.DataFrame(
            {
                "feature": pd.Series(values, dtype=dtype),
                "control": [10.0, 11.0, 12.0, 13.0, 14.0],
            }
        )
        original = df.copy(deep=True)
        for algorithm in ("isolation_forest", "lof"):
            with self.subTest(dtype=dtype, algorithm=algorithm):
                captured = []

                class RecordingScaler(StandardScaler):
                    def fit_transform(self, X, y=None, **kwargs):
                        captured.append(X.copy())
                        return super().fit_transform(X, y, **kwargs)

                detector = ml_anomaly.MLAnomalyDetector(
                    df, algorithm=algorithm, n_neighbors=2
                )
                with patch.object(ml_anomaly, "StandardScaler", RecordingScaler):
                    result = detector.detect_anomalies()

                self.assertEqual(result["evaluated_rows"], len(df))
                self.assertEqual(result["features_used"], ["feature", "control"])
                self.assertIn(result["algorithm"], ("LOF", "IsolationForest"))
                self.assertEqual(len(captured), 1)
                self.assertFalse(captured[0]["feature"].isna().any())
                for idx in original.index[original["feature"].isna()]:
                    self.assertEqual(
                        captured[0].loc[idx, "feature"], expected_median
                    )
                pd.testing.assert_frame_equal(df, original)
                pd.testing.assert_frame_equal(detector.df, original)
                self.assertTrue(0 <= result["anomaly_percentage"] <= 100)
                for anomaly in result["anomalies"]:
                    original_value = original.iloc[anomaly["row_index"]]["feature"]
                    if pd.isna(original_value):
                        self.assertIsNone(anomaly["data"]["feature"])
                    else:
                        self.assertEqual(anomaly["data"]["feature"], original_value)

    def test_fractional_signed_nullable_integer(self):
        self.exercise("Int64", [1, 2, pd.NA, 3, 4], 2.5)

    def test_fractional_unsigned_nullable_integer(self):
        self.exercise("UInt64", [0, 1, pd.NA, 2, 3], 1.5)

    def test_integral_median(self):
        self.exercise("Int64", [1, 2, pd.NA, 4, 5], 3.0)

    def test_nullable_integer_without_missing_values(self):
        self.exercise("Int64", [1, 2, 3, 4, 5], None)

    def test_existing_nullable_float_control(self):
        self.exercise("Float64", [1, 2, pd.NA, 3, 4], 2.5)

    def test_all_missing_integer_control(self):
        self.exercise("Int64", [pd.NA] * 5, 0.0)


if __name__ == "__main__":
    unittest.main()
