import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from experiment_revision.evidence import (
    _validate_target_truth,
    load_modality_predictions,
    load_orion_predictions,
    load_target_frame,
)
from experiment_revision.config import source_root_from_environment


class EvidenceTest(unittest.TestCase):
    def test_orion_schema_and_unique_dates(self):
        frame = load_orion_predictions("y_agri")
        self.assertTrue(
            {"date", "target", "y_true", "y_pred", "model"}.issubset(frame.columns)
        )
        self.assertFalse(frame["date"].duplicated().any())
        self.assertEqual(frame["model"].unique().tolist(), ["RMPF-Orion"])

    def test_target_frame_retains_canonical_metadata(self):
        frame = load_target_frame("y_resident")
        self.assertTrue(
            {
                "date",
                "target",
                "scenario",
                "y_true",
                "y_pred",
                "is_observed",
                "robust_weight",
                "model",
            }.issubset(frame.columns)
        )
        self.assertEqual(frame["target"].unique().tolist(), ["y_resident"])
        self.assertEqual(frame["scenario"].unique().tolist(), ["居民"])

    def test_modality_frame_is_labeled_and_matches_canonical_truth(self):
        target = load_target_frame("y_agri")
        modality = load_modality_predictions("y_agri", "TS+Cloud")
        self.assertEqual(modality["model"].unique().tolist(), ["TS+Cloud"])
        self.assertFalse(modality["date"].duplicated().any())
        joined = modality.merge(target[["date", "y_true"]], on="date", suffixes=("", "_target"))
        self.assertTrue((joined["y_true"] == joined["y_true_target"]).all())

    def test_unknown_target_is_rejected_explicitly(self):
        with self.assertRaisesRegex(ValueError, "unknown target"):
            load_target_frame("not_a_target")

        with self.assertRaisesRegex(ValueError, "unknown target"):
            load_orion_predictions("not_a_target")

    def test_source_root_environment_override_is_supported(self):
        root = source_root_from_environment(
            {"AGNO_PREDICTION_ROOT": r"C:\portable\agno"}
        )
        self.assertEqual(root, Path(r"C:\portable\agno"))

    def test_truth_validation_rejects_nonfinite_and_relative_tolerance(self):
        canonical = pd.DataFrame(
            {"date": pd.to_datetime(["2024-01-01"]), "y_true": [1_000_000_000.0]}
        )
        relative_only_match = pd.DataFrame(
            {
                "date": canonical["date"],
                "y_true": [1_000_000_000.0 + 2e-6],
            }
        )
        with patch("experiment_revision.evidence.load_target_frame", return_value=canonical):
            with self.assertRaisesRegex(ValueError, "mismatched truth"):
                _validate_target_truth(relative_only_match, "y_agri")

        nonfinite = canonical.copy()
        nonfinite["y_true"] = float("nan")
        with patch("experiment_revision.evidence.load_target_frame", return_value=canonical):
            with self.assertRaisesRegex(ValueError, "non-finite truth"):
                _validate_target_truth(nonfinite, "y_agri")
