import unittest

import numpy as np

from experiment_revision.metrics import regression_metrics, tail_split_mask


class MetricsTest(unittest.TestCase):
    def test_metric_formula_matches_existing_predictor(self):
        got = regression_metrics(np.array([10.0, 20.0]), np.array([12.0, 18.0]))
        self.assertEqual(got["N"], 2)
        self.assertAlmostEqual(got["MAE"], 2.0)
        self.assertAlmostEqual(got["RMSE"], 2.0)
        self.assertAlmostEqual(got["MAPE(%)"], 15.0)

    def test_tail_split_uses_last_valid_points(self):
        import pandas as pd

        frame = pd.DataFrame({"valid": [True] * 10})
        mask = tail_split_mask(frame, fraction=0.2, min_points=1)
        self.assertEqual(mask.tolist(), [False] * 8 + [True, True])

    def test_tail_split_uses_chronological_valid_rows_and_caps_size(self):
        import pandas as pd

        frame = pd.DataFrame(
            {
                "date": pd.to_datetime(["2020-01-03", "2020-01-01", "2020-01-02"]),
                "valid": [True, True, False],
            }
        )
        mask = tail_split_mask(frame, fraction=0.5, min_points=10)
        self.assertEqual(mask.tolist(), [True, True, False])
