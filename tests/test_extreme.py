import unittest

import numpy as np
import pandas as pd

from experiment_revision.extreme import label_extremes


class ExtremeTest(unittest.TestCase):
    def test_extreme_flags_depend_only_on_truth(self):
        frame = pd.DataFrame(
            {
                "date": pd.date_range("2024-01-01", periods=100),
                "y_true": np.r_[np.arange(99, dtype=float), 1000.0],
                "y_pred": np.zeros(100),
            }
        )
        a = label_extremes(frame)
        frame["y_pred"] = 999999.0
        b = label_extremes(frame)

        self.assertEqual(a["is_extreme"].tolist(), b["is_extreme"].tolist())
        self.assertTrue(a.loc[a["y_true"].idxmax(), "is_extreme"])

    def test_level_thresholds_are_calculated_per_target(self):
        frame = pd.DataFrame(
            {
                "date": list(pd.date_range("2024-01-01", periods=10)) * 2,
                "target": ["a"] * 10 + ["b"] * 10,
                "y_true": np.r_[np.arange(10, dtype=float), np.arange(100, 110, dtype=float)],
            }
        )

        labeled = label_extremes(frame)

        self.assertTrue(labeled.loc[9, "extreme_level"])
        self.assertTrue(labeled.loc[10, "extreme_level"])

    def test_first_chronological_row_cannot_be_an_extreme_change(self):
        frame = pd.DataFrame(
            {
                "date": pd.to_datetime(["2024-01-03", "2024-01-01", "2024-01-02"]),
                "y_true": [3.0, 1_000.0, 1.0],
            }
        )

        labeled = label_extremes(frame)
        first = labeled.loc[labeled["date"].idxmin()]

        self.assertTrue(first["extreme_level"])
        self.assertFalse(first["extreme_change"])
        self.assertEqual(first["extreme_reason"], "high_level")
