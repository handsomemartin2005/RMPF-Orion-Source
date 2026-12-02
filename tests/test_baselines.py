import json
import unittest

import numpy as np
import pandas as pd

from experiment_revision.baselines import baseline_method_table, run_baselines
from experiment_revision.features import build_lag_features


class BaselineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dates = pd.date_range("2020-01-01", periods=800, freq="D")
        cls.frame = pd.DataFrame(
            {
                "date": cls.dates,
                "y_true": 100 + np.sin(np.arange(800) / 7),
                "is_observed": 1,
            }
        )
        cls.excluded_date = cls.dates[100]
        cls.frame.loc[100, "is_observed"] = 0
        cls.out = run_baselines(cls.frame, "y_agri", _max_epochs=2)

    def test_expected_methods_and_finite_tail_predictions(self):
        expected = {
            "Naive-last",
            "Drift",
            "Seasonal naive",
            "Moving average",
            "Exponential smoothing",
            "Ridge",
            "ElasticNet",
            "Random Forest",
            "ExtraTrees",
            "HistGradientBoosting",
            "NLinear",
            "DLinear",
            "PatchTST",
        }
        self.assertEqual(set(self.out["model"]), expected)
        self.assertEqual(
            self.out.columns.tolist(),
            ["date", "target", "scenario", "model", "y_true", "y_pred", "split"],
        )
        self.assertTrue(
            np.isfinite(
                self.out.loc[self.out["split"].eq("test"), "y_pred"].to_numpy()
            ).all()
        )

    def test_unobserved_finite_truth_is_not_emitted_as_training_truth(self):
        self.assertTrue(np.isfinite(self.frame.loc[100, "y_true"]))
        self.assertFalse(self.out["date"].eq(self.excluded_date).any())

    def test_predictions_at_first_test_date_ignore_current_and_future_truth(self):
        first_test = self.out.loc[self.out["split"].eq("test"), "date"].min()
        changed = self.frame.copy()
        changed.loc[changed["date"].ge(first_test), "y_true"] += 10_000.0
        changed_out = run_baselines(changed, "y_agri", _max_epochs=2)

        original = (
            self.out.loc[self.out["date"].eq(first_test), ["model", "y_pred"]]
            .set_index("model")
            .sort_index()
        )
        perturbed = (
            changed_out.loc[changed_out["date"].eq(first_test), ["model", "y_pred"]]
            .set_index("model")
            .sort_index()
        )
        np.testing.assert_allclose(
            original["y_pred"].to_numpy(),
            perturbed["y_pred"].to_numpy(),
            rtol=0.0,
            atol=1e-6,
        )

    def test_predictions_at_interior_test_date_ignore_current_and_future_truth(self):
        test_dates = self.out.loc[self.out["split"].eq("test"), "date"].unique()
        interior_test = pd.Timestamp(test_dates[20])
        changed = self.frame.copy()
        changed.loc[changed["date"].ge(interior_test), "y_true"] -= 10_000.0
        changed_out = run_baselines(changed, "y_agri", _max_epochs=2)

        original = (
            self.out.loc[self.out["date"].eq(interior_test), ["model", "y_pred"]]
            .set_index("model")
            .sort_index()
        )
        perturbed = (
            changed_out.loc[
                changed_out["date"].eq(interior_test), ["model", "y_pred"]
            ]
            .set_index("model")
            .sort_index()
        )
        np.testing.assert_allclose(
            original["y_pred"].to_numpy(),
            perturbed["y_pred"].to_numpy(),
            rtol=0.0,
            atol=1e-6,
        )

    def test_patchtst_method_table_uses_compact_reference_label(self):
        table = baseline_method_table().set_index("method")
        self.assertEqual(
            table.loc["PatchTST", "implementation_note"],
            "PatchTST-style compact reference",
        )

    def test_patchtst_method_table_records_architecture_parameters(self):
        table = baseline_method_table().set_index("method")
        params = json.loads(table.loc["PatchTST", "key_hyperparameters"])
        self.assertEqual(
            {
                key: params[key]
                for key in (
                    "patch_length",
                    "stride",
                    "d_model",
                    "heads",
                    "encoder_layers",
                    "feed_forward_size",
                    "dropout",
                )
            },
            {
                "patch_length": 3,
                "stride": 1,
                "d_model": 32,
                "heads": 4,
                "encoder_layers": 2,
                "feed_forward_size": 64,
                "dropout": 0.1,
            },
        )


class FeatureTest(unittest.TestCase):
    def test_lags_and_rolling_features_use_only_prior_targets(self):
        dates = pd.date_range("2024-01-01", periods=20, freq="D")
        values = np.arange(20, dtype=float)
        features = build_lag_features(dates, pd.Series(values))

        self.assertEqual(features.loc[14, "lag_1"], 13.0)
        self.assertEqual(features.loc[14, "lag_7"], 7.0)
        self.assertEqual(features.loc[14, "rolling_mean_7"], np.mean(values[7:14]))
        self.assertEqual(features.loc[14, "rolling_mean_14"], np.mean(values[:14]))

        changed = values.copy()
        changed[14:] = 100_000.0
        changed_features = build_lag_features(dates, pd.Series(changed))
        pd.testing.assert_series_equal(features.loc[14], changed_features.loc[14])


if __name__ == "__main__":
    unittest.main()
