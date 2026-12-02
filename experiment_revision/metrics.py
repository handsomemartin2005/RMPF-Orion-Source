"""Shared split and regression metric calculations."""

from math import ceil

import numpy as np
import pandas as pd


def regression_metrics(y_true, y_pred) -> dict[str, float | int]:
    """Calculate the predictor-compatible metrics on finite value pairs."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    valid = np.isfinite(yt) & np.isfinite(yp)
    err = yp[valid] - yt[valid]
    return {
        "N": int(valid.sum()),
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err**2))),
        "MAPE(%)": float(
            np.mean(np.abs(err) / (np.abs(yt[valid]) + 1e-8)) * 100.0
        ),
    }


def tail_split_mask(
    frame: pd.DataFrame, fraction: float = 0.20, min_points: int = 120
) -> pd.Series:
    """Mark the chronologically latest valid rows for the held-out split."""
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    if min_points < 0:
        raise ValueError("min_points must be non-negative")

    if "valid" in frame:
        valid = frame["valid"].fillna(False).astype(bool).to_numpy()
    else:
        required = {"y_true", "y_pred"}
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"frame lacks validity columns: {sorted(missing)}")
        y_true = pd.to_numeric(frame["y_true"], errors="coerce").to_numpy()
        y_pred = pd.to_numeric(frame["y_pred"], errors="coerce").to_numpy()
        valid = np.isfinite(y_true) & np.isfinite(y_pred)

    positions = np.flatnonzero(valid)
    if "date" in frame:
        dates = pd.to_datetime(frame["date"], errors="raise")
        positions = positions[np.argsort(dates.iloc[positions].to_numpy(), kind="stable")]

    selected = min(len(positions), max(ceil(len(positions) * fraction), min_points))
    mask = np.zeros(len(frame), dtype=bool)
    if selected:
        mask[positions[-selected:]] = True
    return pd.Series(mask, index=frame.index, name="is_test")
