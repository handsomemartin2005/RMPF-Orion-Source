"""Canonical loaders for immutable RMPF-Orion evidence CSVs."""

from pathlib import Path

import numpy as np
import pandas as pd

from .config import MODALITY_ROOT, MODALITY_RUNS, ORION_RUNS, TARGET_META


CANONICAL_COLUMNS = [
    "date",
    "target",
    "scenario",
    "y_true",
    "y_pred",
    "is_observed",
    "robust_weight",
    "model",
]


def _target_metadata(target: str) -> dict[str, str]:
    try:
        return TARGET_META[target]
    except KeyError as exc:
        raise ValueError(f"unknown target: {target}") from exc


def _normalise_csv(path: Path, target: str, model: str) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(path)

    raw = pd.read_csv(path)
    required = {"date", "y_true", "y_fit_1step"}
    missing = required.difference(raw.columns)
    if missing:
        raise ValueError(f"{path} lacks required columns: {sorted(missing)}")

    metadata = _target_metadata(target)
    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(raw["date"], errors="raise"),
            "target": target,
            "scenario": metadata["scenario"],
            "y_true": pd.to_numeric(raw["y_true"], errors="coerce"),
            "y_pred": pd.to_numeric(raw["y_fit_1step"], errors="coerce"),
            "is_observed": pd.to_numeric(raw.get("is_observed"), errors="coerce"),
            "robust_weight": pd.to_numeric(raw.get("robust_weight"), errors="coerce"),
            "model": model,
        }
    )
    if frame["date"].duplicated().any():
        raise ValueError(f"{path} contains duplicate dates")
    return frame[CANONICAL_COLUMNS]


def _validate_target_truth(frame: pd.DataFrame, target: str) -> None:
    canonical = load_target_frame(target)
    aligned = frame.merge(
        canonical[["date", "y_true"]],
        on="date",
        how="inner",
        validate="one_to_one",
        suffixes=("", "_target"),
    )
    if aligned.empty:
        raise ValueError(f"{target} evidence has no dates shared with canonical truth")
    evidence_truth = aligned["y_true"].to_numpy(dtype=float)
    canonical_truth = aligned["y_true_target"].to_numpy(dtype=float)
    if not (np.isfinite(evidence_truth).all() and np.isfinite(canonical_truth).all()):
        raise ValueError(f"{target} evidence contains non-finite truth values")
    matches = np.isclose(
        evidence_truth,
        canonical_truth,
        rtol=0.0,
        atol=1e-6,
        equal_nan=False,
    )
    if not matches.all():
        raise ValueError(f"{target} evidence has mismatched truth values")


def load_target_frame(target: str) -> pd.DataFrame:
    """Load the canonical observed target series for one scenario."""
    _target_metadata(target)
    frame = _normalise_csv(ORION_RUNS[target], target, model="Observed")
    frame["y_pred"] = np.nan
    return frame


def load_orion_predictions(target: str) -> pd.DataFrame:
    """Load the immutable RMPF-Orion one-step predictions."""
    _target_metadata(target)
    frame = _normalise_csv(ORION_RUNS[target], target, model="RMPF-Orion")
    _validate_target_truth(frame, target)
    return frame


def load_modality_predictions(target: str, modality: str) -> pd.DataFrame:
    """Load a modality-ablation prediction series using its canonical label."""
    metadata = _target_metadata(target)
    try:
        run_name = MODALITY_RUNS[modality].format(suffix=metadata["suffix"])
    except KeyError as exc:
        raise ValueError(f"unknown modality: {modality}") from exc
    frame = _normalise_csv(MODALITY_ROOT / run_name / "fit_1step.csv", target, modality)
    _validate_target_truth(frame, target)
    return frame
