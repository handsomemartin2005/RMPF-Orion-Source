"""Validation helpers for fair, common-date model comparisons."""

import numpy as np
import pandas as pd


_REQUIRED_COLUMNS = {"date", "model", "y_true"}
_TRUTH_ATOL = 1e-6


def _normalise_comparison_frame(frame: pd.DataFrame) -> pd.DataFrame:
    missing = _REQUIRED_COLUMNS.difference(frame.columns)
    if missing:
        raise ValueError(f"frame lacks required columns: {sorted(missing)}")

    normalised = frame.copy()
    normalised["date"] = pd.to_datetime(normalised["date"], errors="raise")
    normalised["y_true"] = pd.to_numeric(normalised["y_true"], errors="coerce")
    if normalised["model"].isna().any():
        raise ValueError("frame contains missing model labels")
    return normalised


def _assert_unique_date_model_keys(frame: pd.DataFrame) -> None:
    duplicates = frame.duplicated(["date", "model"], keep=False)
    if duplicates.any():
        duplicate_rows = frame.loc[duplicates, ["date", "model"]].head(2)
        raise ValueError(
            "duplicate (date, model) keys found: "
            f"{duplicate_rows.to_dict(orient='records')}"
        )


def assert_truth_consistency(frame: pd.DataFrame) -> None:
    """Ensure all model rows agree on truth at each compared date."""
    normalised = _normalise_comparison_frame(frame)
    _assert_unique_date_model_keys(normalised)
    non_finite = ~np.isfinite(normalised["y_true"].to_numpy(dtype=float))
    if non_finite.any():
        details = normalised.loc[
            non_finite, ["date", "model", "y_true"]
        ].head(2).to_dict(orient="records")
        raise ValueError(f"non-finite y_true values on compared rows: {details}")

    for date, group in normalised.groupby("date", sort=False):
        values = group["y_true"].to_numpy(dtype=float)
        if values.max() - values.min() > _TRUTH_ATOL:
            details = group[["model", "y_true"]].to_dict(orient="records")
            raise ValueError(f"mismatched y_true values on {date}: {details}")


def compare_on_common_dates(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Return all model rows on their shared dates in deterministic long form."""
    if not frames:
        raise ValueError("at least one comparison frame is required")

    combined = pd.concat(
        [_normalise_comparison_frame(frame) for frame in frames],
        ignore_index=True,
        sort=False,
    )
    if combined.empty:
        raise ValueError("comparison frames contain no rows")
    _assert_unique_date_model_keys(combined)

    dates_by_model = [
        set(group["date"])
        for _, group in combined.groupby("model", sort=False)
    ]
    common_dates = set.intersection(*dates_by_model)
    if not common_dates:
        raise ValueError("compared models have no common dates")

    compared = combined.loc[combined["date"].isin(common_dates)].copy()
    assert_truth_consistency(compared)
    return compared.sort_values(["date", "model"], kind="stable").reset_index(drop=True)
