import unittest

import pandas as pd

from experiment_revision.validation import (
    assert_truth_consistency,
    compare_on_common_dates,
)


class ValidationTest(unittest.TestCase):
    def test_compare_returns_deterministic_long_common_date_frame(self):
        alpha = pd.DataFrame(
            {
                "date": pd.to_datetime(["2024-01-03", "2024-01-02", "2024-01-01"]),
                "model": "Alpha",
                "y_true": [3.0, 2.0, 1.0],
                "y_pred": [3.1, 2.1, 1.1],
            }
        )
        beta = pd.DataFrame(
            {
                "date": pd.to_datetime(["2024-01-04", "2024-01-03", "2024-01-02"]),
                "model": "Beta",
                "y_true": [4.0, 3.0, 2.0],
                "y_pred": [4.1, 3.1, 2.1],
            }
        )

        compared = compare_on_common_dates([beta, alpha])

        self.assertEqual(
            compared[["date", "model"]].values.tolist(),
            [
                [pd.Timestamp("2024-01-02"), "Alpha"],
                [pd.Timestamp("2024-01-02"), "Beta"],
                [pd.Timestamp("2024-01-03"), "Alpha"],
                [pd.Timestamp("2024-01-03"), "Beta"],
            ],
        )

    def test_compare_rejects_empty_date_intersection(self):
        alpha = pd.DataFrame(
            {"date": ["2024-01-01"], "model": ["Alpha"], "y_true": [1.0]}
        )
        beta = pd.DataFrame(
            {"date": ["2024-01-02"], "model": ["Beta"], "y_true": [1.0]}
        )

        with self.assertRaisesRegex(ValueError, "no common dates"):
            compare_on_common_dates([alpha, beta])

    def test_compare_rejects_duplicate_date_model_keys(self):
        duplicated = pd.DataFrame(
            {
                "date": ["2024-01-01", "2024-01-01"],
                "model": ["Alpha", "Alpha"],
                "y_true": [1.0, 1.0],
            }
        )
        beta = pd.DataFrame(
            {"date": ["2024-01-01"], "model": ["Beta"], "y_true": [1.0]}
        )

        with self.assertRaisesRegex(ValueError, "duplicate.*date.*model"):
            compare_on_common_dates([duplicated, beta])

    def test_truth_consistency_uses_absolute_tolerance_and_rejects_mismatch(self):
        close = pd.DataFrame(
            {
                "date": ["2024-01-01", "2024-01-01"],
                "model": ["Alpha", "Beta"],
                "y_true": [1.0, 1.0 + 5e-7],
            }
        )
        assert_truth_consistency(close)

        mismatch = close.copy()
        mismatch.loc[1, "y_true"] = 1.0 + 2e-6
        with self.assertRaisesRegex(ValueError, "mismatched y_true"):
            assert_truth_consistency(mismatch)

    def test_truth_consistency_rejects_pairwise_range_over_tolerance(self):
        frame = pd.DataFrame(
            {
                "date": ["2024-01-01"] * 3,
                "model": ["Alpha", "Beta", "Gamma"],
                "y_true": [0.0, 0.9e-6, -0.9e-6],
            }
        )

        with self.assertRaisesRegex(ValueError, "mismatched y_true"):
            assert_truth_consistency(frame)

    def test_truth_consistency_rejects_all_nan_truth(self):
        frame = pd.DataFrame(
            {
                "date": ["2024-01-01", "2024-01-01"],
                "model": ["Alpha", "Beta"],
                "y_true": [float("nan"), float("nan")],
            }
        )

        with self.assertRaisesRegex(ValueError, "non-finite y_true"):
            assert_truth_consistency(frame)
