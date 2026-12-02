import unittest
from pathlib import Path

import pandas as pd

from experiment_revision.plotting import build_all_figures


ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = ROOT / "artifacts" / "experiment_revision"
FIGURE_DIR = ROOT / "figure"
BASELINE_MODELS = ["Observed", "RMPF-Orion", "Naive-last", "Ridge", "NLinear"]
MODALITY_MODELS = ["TS", "TS+Text", "TS+Cloud", "TS+Text+Cloud"]


class PlottingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.outputs = [Path(path) for path in build_all_figures()]
        cls.baseline_plot_data = pd.read_csv(
            ARTIFACT_DIR / "baseline_comparison_plot_data.csv"
        )
        cls.extreme_plot_data = pd.read_csv(
            ARTIFACT_DIR / "extreme_multimodal_plot_data.csv"
        )

    def test_expected_figure_files_are_created_at_publication_size(self):
        expected = {
            FIGURE_DIR / "baseline_comparison_by_scenario.png",
            FIGURE_DIR / "baseline_comparison_by_scenario.pdf",
            FIGURE_DIR / "extreme_multimodal_comparison.png",
            FIGURE_DIR / "extreme_multimodal_comparison.pdf",
        }
        self.assertEqual(set(self.outputs), expected)
        for path in self.outputs:
            self.assertTrue(path.exists(), path)
            self.assertGreater(path.stat().st_size, 10_000, path)

    def test_baseline_plot_data_has_exact_model_set_and_last_120_dates(self):
        plotted = self.baseline_plot_data
        self.assertEqual(set(plotted["model"]), set(BASELINE_MODELS))
        self.assertEqual(plotted["target"].nunique(), 3)
        self.assertEqual(len(plotted), 3 * 120 * len(BASELINE_MODELS))
        self.assertTrue(
            (plotted.groupby(["target", "model"]).size() == 120).all()
        )
        self.assertTrue((plotted.groupby("target")["date"].nunique() == 120).all())

        source = pd.read_csv(ARTIFACT_DIR / "baseline_predictions.csv")
        for target, group in plotted.groupby("target"):
            expected_dates = sorted(source.loc[source["target"].eq(target), "date"].unique())[
                -120:
            ]
            self.assertEqual(sorted(group["date"].unique()), expected_dates)

    def test_baseline_plot_data_values_equal_frozen_predictions(self):
        plotted = self.baseline_plot_data.sort_values(
            ["target", "date", "model"]
        ).reset_index(drop=True)
        source = pd.read_csv(ARTIFACT_DIR / "baseline_predictions.csv")
        frames = []
        for target, target_source in source.groupby("target", sort=False):
            dates = sorted(target_source["date"].unique())[-120:]
            selected = target_source.loc[
                target_source["date"].isin(dates)
                & target_source["model"].isin(BASELINE_MODELS[1:]),
                ["date", "target", "scenario", "model", "y_true", "y_pred"],
            ].copy()
            observed = selected.loc[
                selected["model"].eq("RMPF-Orion"),
                ["date", "target", "scenario", "y_true"],
            ].copy()
            observed["model"] = "Observed"
            observed["y_pred"] = observed["y_true"]
            frames.extend([selected, observed])
        expected = pd.concat(frames, ignore_index=True)[plotted.columns]
        expected = expected.sort_values(["target", "date", "model"]).reset_index(
            drop=True
        )
        pd.testing.assert_frame_equal(plotted, expected, check_exact=True)

    def test_extreme_plot_data_has_exact_models_groups_and_source_values(self):
        plotted = self.extreme_plot_data
        self.assertEqual(set(plotted["model"]), set(MODALITY_MODELS))
        self.assertEqual(set(plotted["evaluation"]), {"Full test", "Extreme subset"})
        self.assertEqual(len(plotted), 3 * 2 * len(MODALITY_MODELS))

        source_frames = []
        for evaluation, name in (
            ("Full test", "modality_metrics_all.csv"),
            ("Extreme subset", "extreme_case_metrics.csv"),
        ):
            frame = pd.read_csv(ARTIFACT_DIR / name)
            frame.insert(0, "evaluation", evaluation)
            source_frames.append(frame)
        expected = pd.concat(source_frames, ignore_index=True)[plotted.columns]
        order = ["target", "evaluation", "model"]
        pd.testing.assert_frame_equal(
            plotted.sort_values(order).reset_index(drop=True),
            expected.sort_values(order).reset_index(drop=True),
            check_exact=True,
        )

    def test_extreme_plot_data_preserves_group_specific_sample_counts(self):
        counts = self.extreme_plot_data.groupby(["target", "evaluation"])["N"].unique()
        self.assertTrue((counts.map(len) == 1).all())
        self.assertEqual(
            {
                (target, evaluation): int(values[0])
                for (target, evaluation), values in counts.items()
            },
            {
                ("y_agri", "Full test"): 569,
                ("y_agri", "Extreme subset"): 111,
                ("y_proxy_industry", "Full test"): 167,
                ("y_proxy_industry", "Extreme subset"): 33,
                ("y_resident", "Full test"): 569,
                ("y_resident", "Extreme subset"): 113,
            },
        )

    def test_plotting_refreshes_checksums_for_both_plot_data_files(self):
        names = {
            line.split("  ", 1)[1]
            for line in (ARTIFACT_DIR / "checksums.sha256")
            .read_text(encoding="utf-8")
            .splitlines()
        }
        self.assertIn("baseline_comparison_plot_data.csv", names)
        self.assertIn("extreme_multimodal_plot_data.csv", names)


if __name__ == "__main__":
    unittest.main()
