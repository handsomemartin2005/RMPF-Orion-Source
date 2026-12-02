import ast
import hashlib
import inspect
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from experiment_revision.baselines import DEEP_PARAMS, baseline_method_table
from experiment_revision.artifact_contract import (
    CONDITIONAL_ARTIFACTS,
    REQUIRED_ARTIFACTS,
)
import experiment_revision.run_pipeline as pipeline_module
from experiment_revision.run_pipeline import (
    align_baseline_orion,
    align_modality_evidence,
    parse_manuscript_baselines,
    reconciliation_explanation,
    write_checksums,
)


def _prediction(model, dates, truth, predictions):
    return pd.DataFrame(
        {
            "date": pd.to_datetime(dates),
            "target": "y_agri",
            "scenario": "农业",
            "model": model,
            "y_true": truth,
            "y_pred": predictions,
        }
    )


class PipelineTest(unittest.TestCase):
    def test_configuration_exports_exact_ml_schema_and_derived_source_lines(self):
        reconciliation = pd.DataFrame(
            {"source_path": ["historical_baseline_snapshot.csv"], "source_line": [2]}
        )
        active_validation = pd.DataFrame({"source_line": [132, 118, 125]})
        source_manifest = pd.DataFrame({"relative_identity": ["source.csv"]})
        config = pipeline_module._configuration(
            reconciliation, active_validation, source_manifest
        )
        schema = config["ml_feature_schema"]

        self.assertEqual(
            schema["columns"],
            [
                *[f"lag_{lag}" for lag in range(1, 8)],
                "rolling_mean_7",
                "rolling_std_7",
                "rolling_mean_14",
                "rolling_std_14",
                "day_of_week_sin",
                "day_of_week_cos",
                "month_sin",
                "month_cos",
                "linear_time",
            ],
        )
        self.assertEqual(schema["rolling"]["shift"], 1)
        self.assertEqual(schema["rolling"]["windows"], [7, 14])
        self.assertEqual(schema["fitting_scope"], "chronological training rows only")
        self.assertIn("training rows only", schema["scaling"]["Ridge"])
        self.assertEqual(
            config["source_paths"]["current_table_lines"],
            "118-132",
        )
        self.assertTrue(
            config["source_paths"]["historical_snapshot_source"].endswith(
                "historical_baseline_snapshot.csv"
            )
        )
        self.assertTrue(
            config["source_paths"]["current_table_source"].endswith(
                "section\\experiments.tex"
            )
        )
        self.assertEqual(config["source_input_manifest_rows"], 1)
        self.assertEqual(
            set(config["pipeline_execution_environment"]),
            {"python", "platform", "pandas", "numpy", "scikit_learn", "torch"},
        )

    def test_method_table_has_13_rows_feature_schema_and_adam_metadata(self):
        table = baseline_method_table()
        self.assertEqual(len(table), 13)
        self.assertFalse(table["method"].duplicated().any())
        ridge_schema = json.loads(
            table.set_index("method").loc["Ridge", "feature_schema"]
        )
        self.assertEqual(ridge_schema["lags"], list(range(1, 8)))
        self.assertEqual(ridge_schema["rolling_windows"], [7, 14])
        self.assertEqual(ridge_schema["rolling_shift"], 1)
        self.assertIn("training rows only", ridge_schema["scaling"])
        deep_params = json.loads(
            table.set_index("method").loc["PatchTST", "key_hyperparameters"]
        )
        self.assertEqual(DEEP_PARAMS["optimizer"], "Adam")
        self.assertEqual(deep_params["optimizer"], "Adam")

    def test_production_pipeline_does_not_pass_test_epoch_override(self):
        tree = ast.parse(inspect.getsource(pipeline_module.run_pipeline))
        calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "run_baselines"
        ]
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(calls[0].args), 2)
        self.assertNotIn("_max_epochs", {keyword.arg for keyword in calls[0].keywords})

    def test_baseline_and_orion_metrics_use_one_finite_tail_intersection(self):
        dates = pd.date_range("2024-01-01", periods=5)
        baseline = pd.concat(
            [
                _prediction("A", dates, range(5), range(5)).assign(split="test"),
                _prediction("B", dates, range(5), range(5)).assign(split="test"),
            ],
            ignore_index=True,
        )
        baseline.loc[
            baseline["model"].eq("B") & baseline["date"].eq(dates[1]), "y_pred"
        ] = np.nan
        orion = _prediction("RMPF-Orion", dates[2:], range(2, 5), range(2, 5))

        predictions, baseline_metrics, orion_metrics = align_baseline_orion(
            baseline, orion, pd.Index(dates[1:4])
        )

        self.assertEqual(predictions["date"].unique().tolist(), [dates[2], dates[3]])
        self.assertEqual(predictions.groupby("model").size().to_dict(), {"A": 2, "B": 2, "RMPF-Orion": 2})
        self.assertEqual(baseline_metrics["N"].tolist(), [2, 2])
        self.assertEqual(orion_metrics["N"].tolist(), [2])

    def test_modality_outputs_share_dates_and_truth_defined_extreme_flags(self):
        dates = pd.date_range("2024-01-01", periods=20)
        truth = np.r_[1000.0, np.arange(1.0, 20.0)]
        frames = {
            model: _prediction(model, dates, truth, truth + offset)
            for model, offset in {
                "TS": 4.0,
                "TS+Text": 3.0,
                "TS+Cloud": 2.0,
                "TS+Text+Cloud": 1.0,
            }.items()
        }
        frames["TS+Cloud"] = frames["TS+Cloud"].iloc[1:].copy()

        predictions, full_metrics, extreme_dates, extreme_metrics = align_modality_evidence(
            list(frames.values()), pd.Index(dates)
        )

        self.assertEqual(predictions["date"].nunique(), 19)
        self.assertTrue((predictions.groupby("date")["is_extreme"].nunique() == 1).all())
        self.assertFalse(extreme_dates["date"].duplicated().any())
        self.assertTrue(extreme_dates["is_extreme"].all())
        self.assertEqual(full_metrics["N"].unique().tolist(), [19])
        self.assertGreater(extreme_metrics["N"].min(), 0)

    def test_manuscript_parser_retains_metric_values_and_source_lines(self):
        source = """before
\\label{tab:baseline_compare}
Naive-last & 1.20 & 2.30 & 3.40 & 4.50 & 5.60 & 6.70 \\\\
\\textbf{RMPF-Orion} & \\textbf{1.10} & \\textbf{2.20} & \\textbf{3.30} & \\textbf{4.40} & \\textbf{5.50} & \\textbf{6.60} \\\\
\\end{table}
"""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "experiments.tex"
            path.write_text(source, encoding="utf-8")
            parsed = parse_manuscript_baselines(path)

        self.assertEqual(len(parsed), 12)
        selected = parsed.loc[
            parsed["model"].eq("RMPF-Orion")
            & parsed["target"].eq("y_proxy_industry")
            & parsed["metric"].eq("MAPE(%)")
        ].iloc[0]
        self.assertEqual(selected["manuscript_value"], 6.60)
        self.assertEqual(selected["source_line"], 4)

    def test_current_nine_cell_table_parser_and_real_validation(self):
        parsed = pipeline_module.parse_active_baseline_table(
            pipeline_module.MANUSCRIPT_PATH
        )
        self.assertEqual(len(parsed), 14 * 3 * 3)
        self.assertEqual(set(parsed["metric"]), {"MAE", "RMSE", "MAPE(%)"})
        selected = parsed.loc[
            parsed["model"].eq("RMPF-Orion")
            & parsed["target"].eq("y_proxy_industry")
            & parsed["metric"].eq("MAPE(%)")
        ].iloc[0]
        self.assertEqual(selected["active_value"], 6.42)
        self.assertEqual(selected["source_line"], 132)
        self.assertEqual(selected["source_cell_index"], 9)

        validation = pipeline_module.validate_active_baseline_table(
            parsed,
            pd.read_csv(pipeline_module.ARTIFACT_ROOT / "baseline_metrics.csv"),
            pd.read_csv(pipeline_module.ARTIFACT_ROOT / "orion_tail_metrics.csv"),
        )
        self.assertEqual(len(validation), 126)
        self.assertTrue(validation["passes"].all())
        self.assertEqual(validation["source_line"].min(), 118)
        self.assertEqual(validation["source_line"].max(), 132)

    def test_historical_snapshot_is_explicit_immutable_provenance(self):
        path = pipeline_module.ARTIFACT_ROOT / "historical_baseline_snapshot.csv"
        before = hashlib.sha256(path.read_bytes()).hexdigest()
        snapshot = pipeline_module.load_historical_baseline_snapshot(path)
        after = hashlib.sha256(path.read_bytes()).hexdigest()
        self.assertEqual(before, after)
        self.assertEqual(len(snapshot), 84)
        self.assertEqual(snapshot["model"].nunique(), 14)
        self.assertEqual(set(snapshot["metric"]), {"MAE", "MAPE(%)"})
        self.assertTrue(snapshot["source_path"].eq(str(path)).all())
        self.assertTrue(
            snapshot["provenance_note"].str.contains("Frozen from pre-revision").all()
        )

    def test_historical_reconciliation_remains_84_cells_and_81_discrepancies(self):
        reconciliation = pipeline_module.reconcile_metrics(
            pd.read_csv(pipeline_module.ARTIFACT_ROOT / "baseline_metrics.csv"),
            pd.read_csv(pipeline_module.ARTIFACT_ROOT / "orion_tail_metrics.csv"),
            pipeline_module.ARTIFACT_ROOT / "historical_baseline_snapshot.csv",
        )
        self.assertEqual(len(reconciliation), 84)
        self.assertEqual(int(reconciliation["exceeds_0_01"].sum()), 81)
        self.assertTrue(
            reconciliation["source_path"]
            .str.endswith("historical_baseline_snapshot.csv")
            .all()
        )
        self.assertFalse(
            reconciliation["comparison_identity"]
            .str.contains("current manuscript")
            .any()
        )

    def test_source_manifest_covers_and_hashes_all_consumed_external_inputs(self):
        manifest = pipeline_module.build_source_input_manifest()
        self.assertEqual(len(manifest), 24)
        self.assertEqual(
            manifest["role"].value_counts().to_dict(),
            {
                "orion_fit_prediction": 3,
                "modality_fit_prediction": 12,
                "prediction_run_info": 3,
                "target_checkpoint_config": 3,
                "trainer_state": 3,
            },
        )
        self.assertFalse(manifest["relative_identity"].duplicated().any())
        for row in manifest.itertuples(index=False):
            path = pipeline_module.SOURCE_ROOT / row.relative_identity
            self.assertEqual(path.stat().st_size, row.byte_size)
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), row.sha256)

    def test_checksums_cover_csv_and_json_but_not_the_checksum_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in [*REQUIRED_ARTIFACTS, *CONDITIONAL_ARTIFACTS]:
                (root / name).write_text(f"{name}\n", encoding="utf-8")
            (root / "ignored.txt").write_text("x", encoding="utf-8")
            checksum_path = write_checksums(root)
            lines = checksum_path.read_text(encoding="utf-8").splitlines()

        self.assertEqual(len(lines), len(REQUIRED_ARTIFACTS) + len(CONDITIONAL_ARTIFACTS))
        self.assertTrue(lines[0].endswith(f"  {REQUIRED_ARTIFACTS[0]}"))
        self.assertTrue(lines[-1].endswith(f"  {CONDITIONAL_ARTIFACTS[-1]}"))
        self.assertFalse(any("checksums.sha256" in line for line in lines))

    def test_reconciliation_explanations_distinguish_immutable_and_retrained_models(self):
        orion = reconciliation_explanation("RMPF-Orion", True)
        deep = reconciliation_explanation("PatchTST", True)
        baseline = reconciliation_explanation("Ridge", True)

        self.assertIn("immutable", orion)
        self.assertNotIn("200-epoch", orion)
        self.assertIn("200-epoch", deep)
        self.assertIn("fixed-protocol implementation", baseline)


if __name__ == "__main__":
    unittest.main()
