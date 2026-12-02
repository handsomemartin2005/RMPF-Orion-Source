"""Leakage-safe univariate features for one-step baseline forecasts."""

import numpy as np
import pandas as pd


ML_FEATURE_COLUMNS = [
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
]

ML_FEATURE_SCHEMA = {
    "columns": ML_FEATURE_COLUMNS,
    "lags": list(range(1, 8)),
    "lag_source": "prior y_true observations only",
    "rolling": {
        "statistics": ["mean", "sample standard deviation"],
        "windows": [7, 14],
        "shift": 1,
        "min_periods": "equal to window length",
    },
    "calendar_encoding": {
        "day_of_week": {"period": 7, "components": ["sin", "cos"]},
        "month": {"period": 12, "components": ["sin", "cos"]},
    },
    "linear_time_index": {"start": 0, "step": 1},
    "fitting_scope": "chronological training rows only",
    "scaling": {
        "Ridge": "StandardScaler fit on chronological training rows only",
        "ElasticNet": "StandardScaler fit on chronological training rows only",
        "Random Forest": "none",
        "ExtraTrees": "none",
        "HistGradientBoosting": "none",
    },
}


def build_lag_features(dates, target_values) -> pd.DataFrame:
    """Build lag, trailing-window, calendar, and time features.

    Target-derived values at row ``t`` are calculated only from rows before
    ``t``.  In particular, rolling statistics shift by one row before the
    window is evaluated.
    """
    date_series = pd.Series(pd.to_datetime(dates, errors="raise")).reset_index(
        drop=True
    )
    values = pd.Series(target_values, dtype=float).reset_index(drop=True)
    if len(date_series) != len(values):
        raise ValueError("dates and target_values must have equal length")

    features = pd.DataFrame(index=pd.RangeIndex(len(values)))
    for lag in range(1, 8):
        features[f"lag_{lag}"] = values.shift(lag)

    prior = values.shift(1)
    for window in (7, 14):
        rolling = prior.rolling(window=window, min_periods=window)
        features[f"rolling_mean_{window}"] = rolling.mean()
        features[f"rolling_std_{window}"] = rolling.std()

    day_angle = 2.0 * np.pi * date_series.dt.dayofweek.to_numpy() / 7.0
    month_angle = 2.0 * np.pi * (date_series.dt.month.to_numpy() - 1) / 12.0
    features["day_of_week_sin"] = np.sin(day_angle)
    features["day_of_week_cos"] = np.cos(day_angle)
    features["month_sin"] = np.sin(month_angle)
    features["month_cos"] = np.cos(month_angle)
    features["linear_time"] = np.arange(len(values), dtype=float)
    return features[ML_FEATURE_COLUMNS]
