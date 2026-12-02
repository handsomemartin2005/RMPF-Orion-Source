"""Truth-defined extreme-case labels for already-selected test rows."""

import numpy as np
import pandas as pd


_REQUIRED_COLUMNS = {"date", "y_true"}


def _label_one_target(group: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return flags and reasons in chronological order for one target group."""
    values = pd.to_numeric(group["y_true"], errors="coerce").to_numpy(dtype=float)
    finite_values = np.isfinite(values)
    level = np.zeros(len(group), dtype=bool)
    change = np.zeros(len(group), dtype=bool)

    if finite_values.any():
        q05, q95 = np.percentile(values[finite_values], [5, 95])
        level = finite_values & ((values <= q05) | (values >= q95))

    previous = np.r_[np.nan, values[:-1]]
    relative_change = np.abs(values - previous) / np.maximum(np.abs(previous), 1e-8)
    finite_changes = np.isfinite(relative_change)
    if finite_changes.any():
        q90_change = np.percentile(relative_change[finite_changes], 90)
        change = finite_changes & (relative_change >= q90_change)

    reasons = np.full(len(group), "", dtype=object)
    if level.any():
        if finite_values.any():
            q05, q95 = np.percentile(values[finite_values], [5, 95])
            low = level & (values <= q05)
            high = level & ~low & (values >= q95)
            reasons[low] = "low_level"
            reasons[high] = "high_level"
    reasons[change] = np.where(
        reasons[change] == "", "large_change", reasons[change] + ";large_change"
    )
    return level, change, reasons


def label_extremes(frame: pd.DataFrame) -> pd.DataFrame:
    """Label truth-defined level and relative-change extremes.

    The caller is responsible for passing the rows in its chosen test set.
    When a ``target`` column is available, thresholds are computed separately
    for each target; otherwise the frame is treated as one target series.
    """
    missing = _REQUIRED_COLUMNS.difference(frame.columns)
    if missing:
        raise ValueError(f"frame lacks required columns: {sorted(missing)}")

    labeled = frame.copy()
    labeled["date"] = pd.to_datetime(labeled["date"], errors="raise")
    labeled["_row_order"] = np.arange(len(labeled))
    level = np.zeros(len(labeled), dtype=bool)
    change = np.zeros(len(labeled), dtype=bool)
    reasons = np.full(len(labeled), "", dtype=object)

    groups = (
        labeled.groupby("target", sort=False, dropna=False)
        if "target" in labeled
        else [(None, labeled)]
    )
    for _, group in groups:
        chronological = group.sort_values(["date", "_row_order"], kind="stable")
        positions = chronological["_row_order"].to_numpy(dtype=int)
        group_level, group_change, group_reasons = _label_one_target(chronological)
        level[positions] = group_level
        change[positions] = group_change
        reasons[positions] = group_reasons

    labeled["extreme_level"] = level
    labeled["extreme_change"] = change
    labeled["is_extreme"] = level | change
    labeled["extreme_reason"] = reasons
    return labeled.drop(columns="_row_order")
