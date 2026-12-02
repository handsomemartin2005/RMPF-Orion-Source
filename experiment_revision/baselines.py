"""Fixed-protocol statistical, sklearn, and compact deep baselines."""

from __future__ import annotations

from copy import deepcopy
from json import dumps
from math import ceil

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .config import TARGET_META
from .features import ML_FEATURE_SCHEMA, build_lag_features
from .metrics import tail_split_mask


BASELINE_PARAMS = {
    "Naive-last": {"lag": 1},
    "Drift": {"lookback": 7},
    "Seasonal naive": {"season": 7},
    "Moving average": {"window": 7},
    "Exponential smoothing": {"alpha": 0.3},
    "Ridge": {"alpha": 1.0},
    "ElasticNet": {
        "alpha": 0.001,
        "l1_ratio": 0.5,
        "max_iter": 10000,
        "random_state": 42,
    },
    "Random Forest": {
        "n_estimators": 300,
        "max_depth": 12,
        "min_samples_leaf": 2,
        "random_state": 42,
        "n_jobs": -1,
    },
    "ExtraTrees": {
        "n_estimators": 300,
        "max_depth": 12,
        "min_samples_leaf": 2,
        "random_state": 42,
        "n_jobs": -1,
    },
    "HistGradientBoosting": {
        "max_iter": 300,
        "learning_rate": 0.05,
        "max_leaf_nodes": 31,
        "l2_regularization": 0.1,
        "random_state": 42,
    },
}

DEEP_PARAMS = {
    "input_window": 7,
    "horizon": 1,
    "batch_size": 32,
    "learning_rate": 1e-3,
    "optimizer": "Adam",
    "loss": "MSE",
    "max_epochs": 200,
    "early_stopping_patience": 20,
    "validation_fraction": 0.15,
    "seed": 42,
}

DEEP_ARCHITECTURE_PARAMS = {
    "NLinear": {
        "normalization": "subtract and restore final input value",
        "linear_input": 7,
        "linear_output": 1,
    },
    "DLinear": {
        "moving_average_kernel": 3,
        "trend_linear_input": 7,
        "remainder_linear_input": 7,
        "linear_output": 1,
    },
    "PatchTST": {
        "patch_length": 3,
        "stride": 1,
        "d_model": 32,
        "heads": 4,
        "encoder_layers": 2,
        "feed_forward_size": 64,
        "dropout": 0.1,
        "head": "flattened linear",
    },
}

MODEL_ORDER = list(BASELINE_PARAMS) + ["NLinear", "DLinear", "PatchTST"]
OUTPUT_COLUMNS = [
    "date",
    "target",
    "scenario",
    "model",
    "y_true",
    "y_pred",
    "split",
]


def baseline_method_table() -> pd.DataFrame:
    """Return reproducible labels and parameters for the manuscript table."""
    rows = []
    for method, params in BASELINE_PARAMS.items():
        if method in {"Ridge", "ElasticNet"}:
            strategy = "fit on chronological training rows; training-only scaling"
        elif method in {"Random Forest", "ExtraTrees", "HistGradientBoosting"}:
            strategy = "fit on chronological training rows"
        else:
            strategy = "rolling one-step prediction"
        rows.append(
            {
                "method": method,
                "input_history": "prior observations",
                "key_hyperparameters": dumps(params, sort_keys=True),
                "training_strategy": strategy,
                "implementation_note": "fixed-protocol baseline",
                "feature_schema": (
                    dumps(
                        {
                            "columns": ML_FEATURE_SCHEMA["columns"],
                            "lags": ML_FEATURE_SCHEMA["lags"],
                            "lag_source": ML_FEATURE_SCHEMA["lag_source"],
                            "rolling_statistics": ML_FEATURE_SCHEMA["rolling"]["statistics"],
                            "rolling_windows": ML_FEATURE_SCHEMA["rolling"]["windows"],
                            "rolling_shift": ML_FEATURE_SCHEMA["rolling"]["shift"],
                            "rolling_min_periods": ML_FEATURE_SCHEMA["rolling"]["min_periods"],
                            "calendar_encoding": ML_FEATURE_SCHEMA["calendar_encoding"],
                            "linear_time_index": ML_FEATURE_SCHEMA["linear_time_index"],
                            "fitting_scope": ML_FEATURE_SCHEMA["fitting_scope"],
                            "scaling": ML_FEATURE_SCHEMA["scaling"][method],
                        },
                        sort_keys=True,
                    )
                    if method in ML_FEATURE_SCHEMA["scaling"]
                    else "not applicable: no engineered ML feature matrix"
                ),
            }
        )

    for method in ("NLinear", "DLinear", "PatchTST"):
        note = (
            "PatchTST-style compact reference"
            if method == "PatchTST"
            else f"{method} compact reproducible reference"
        )
        rows.append(
            {
                "method": method,
                "input_history": "7-day window; horizon 1",
                "key_hyperparameters": dumps(
                    DEEP_PARAMS | DEEP_ARCHITECTURE_PARAMS[method], sort_keys=True
                ),
                "training_strategy": "chronological 15% validation tail; early stopping",
                "implementation_note": note,
                "feature_schema": "not applicable: raw 7-day target window",
            }
        )
    return pd.DataFrame(rows)


class _NLinear(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(7, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        final = x[:, -1:]
        return self.linear(x - final) + final


class _DLinear(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.trend = nn.Linear(7, 1)
        self.remainder = nn.Linear(7, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        padded = torch.nn.functional.pad(x.unsqueeze(1), (1, 1), mode="replicate")
        moving_average = torch.nn.functional.avg_pool1d(
            padded,
            kernel_size=DEEP_ARCHITECTURE_PARAMS["DLinear"]["moving_average_kernel"],
            stride=1,
        ).squeeze(1)
        return self.trend(moving_average) + self.remainder(x - moving_average)


class _PatchTST(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        params = DEEP_ARCHITECTURE_PARAMS["PatchTST"]
        patch_count = (
            DEEP_PARAMS["input_window"] - params["patch_length"]
        ) // params["stride"] + 1
        self.patch_projection = nn.Linear(params["patch_length"], params["d_model"])
        self.position = nn.Parameter(torch.zeros(1, patch_count, params["d_model"]))
        layer = nn.TransformerEncoderLayer(
            d_model=params["d_model"],
            nhead=params["heads"],
            dim_feedforward=params["feed_forward_size"],
            dropout=params["dropout"],
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=params["encoder_layers"]
        )
        self.head = nn.Linear(patch_count * params["d_model"], 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        params = DEEP_ARCHITECTURE_PARAMS["PatchTST"]
        patches = x.unfold(
            dimension=1, size=params["patch_length"], step=params["stride"]
        )
        encoded = self.encoder(self.patch_projection(patches) + self.position)
        return self.head(encoded.flatten(start_dim=1))


def _validate_and_sort(target_frame: pd.DataFrame, target: str) -> pd.DataFrame:
    if target not in TARGET_META:
        raise ValueError(f"unknown target: {target}")
    missing = {"date", "y_true"}.difference(target_frame.columns)
    if missing:
        raise ValueError(f"target frame lacks required columns: {sorted(missing)}")

    frame = target_frame.copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="raise")
    if frame["date"].duplicated().any():
        raise ValueError("target frame contains duplicate dates")
    frame["y_true"] = pd.to_numeric(frame["y_true"], errors="coerce")
    return frame.sort_values("date", kind="stable").reset_index(drop=True)


def _observed_values(frame: pd.DataFrame) -> tuple[pd.Series, np.ndarray]:
    finite = np.isfinite(frame["y_true"].to_numpy(dtype=float))
    if "is_observed" in frame:
        observed = (
            pd.to_numeric(frame["is_observed"], errors="coerce")
            .fillna(0)
            .ne(0)
            .to_numpy()
        )
    else:
        observed = np.ones(len(frame), dtype=bool)
    valid = finite & observed
    values = frame["y_true"].where(valid)
    return values, valid


def _statistical_predictions(values: pd.Series) -> dict[str, np.ndarray]:
    data = values.to_numpy(dtype=float)
    n = len(data)
    predictions: dict[str, np.ndarray] = {
        "Naive-last": values.shift(1).to_numpy(dtype=float),
        "Seasonal naive": values.shift(7).to_numpy(dtype=float),
        "Moving average": (
            values.shift(1).rolling(7, min_periods=7).mean().to_numpy(dtype=float)
        ),
    }

    drift = np.full(n, np.nan, dtype=float)
    for position in range(7, n):
        recent, oldest = data[position - 1], data[position - 7]
        if np.isfinite(recent) and np.isfinite(oldest):
            drift[position] = recent + (recent - oldest) / 6.0
    predictions["Drift"] = drift

    smoothed = np.full(n, np.nan, dtype=float)
    state = np.nan
    alpha = BASELINE_PARAMS["Exponential smoothing"]["alpha"]
    for position, value in enumerate(data):
        smoothed[position] = state
        if np.isfinite(value):
            state = value if not np.isfinite(state) else alpha * value + (1 - alpha) * state
    predictions["Exponential smoothing"] = smoothed
    return predictions


def _sklearn_predictions(
    features: pd.DataFrame,
    values: pd.Series,
    valid: np.ndarray,
    is_test: np.ndarray,
) -> dict[str, np.ndarray]:
    feature_values = features.to_numpy(dtype=float)
    complete = np.isfinite(feature_values).all(axis=1)
    train = valid & ~is_test & complete
    if not train.any():
        raise ValueError("no complete training rows are available for baselines")

    models = {
        "Ridge": make_pipeline(
            StandardScaler(), Ridge(**BASELINE_PARAMS["Ridge"])
        ),
        "ElasticNet": make_pipeline(
            StandardScaler(), ElasticNet(**BASELINE_PARAMS["ElasticNet"])
        ),
        "Random Forest": RandomForestRegressor(**BASELINE_PARAMS["Random Forest"]),
        "ExtraTrees": ExtraTreesRegressor(**BASELINE_PARAMS["ExtraTrees"]),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            **BASELINE_PARAMS["HistGradientBoosting"]
        ),
    }

    predictions = {}
    for name, estimator in models.items():
        estimator.fit(feature_values[train], values.to_numpy(dtype=float)[train])
        result = np.full(len(values), np.nan, dtype=float)
        result[complete] = estimator.predict(feature_values[complete])
        predictions[name] = result
    return predictions


def _window_matrix(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    windows = np.full((len(values), 7), np.nan, dtype=float)
    complete = np.zeros(len(values), dtype=bool)
    for position in range(7, len(values)):
        window = values[position - 7 : position]
        if np.isfinite(window).all():
            windows[position] = window
            complete[position] = True
    return windows, complete


def _fit_deep_model(
    model: nn.Module,
    windows: np.ndarray,
    values: np.ndarray,
    valid: np.ndarray,
    is_test: np.ndarray,
    max_epochs: int,
) -> np.ndarray:
    candidates = np.flatnonzero(valid & ~is_test & np.isfinite(windows).all(axis=1))
    if len(candidates) < 2:
        raise ValueError("at least two deep training windows are required")

    validation_size = max(1, ceil(len(candidates) * DEEP_PARAMS["validation_fraction"]))
    fit_positions = candidates[:-validation_size]
    validation_positions = candidates[-validation_size:]
    if not len(fit_positions):
        raise ValueError("deep training split is empty")

    scale_values = np.concatenate(
        [windows[fit_positions].reshape(-1), values[fit_positions]]
    )
    mean = float(scale_values.mean())
    scale = float(scale_values.std())
    if not np.isfinite(scale) or scale == 0.0:
        scale = 1.0

    def tensors(positions: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.tensor((windows[positions] - mean) / scale, dtype=torch.float32)
        y = torch.tensor(
            ((values[positions] - mean) / scale)[:, None], dtype=torch.float32
        )
        return x, y

    train_x, train_y = tensors(fit_positions)
    validation_x, validation_y = tensors(validation_positions)
    generator = torch.Generator().manual_seed(DEEP_PARAMS["seed"])
    loader = DataLoader(
        TensorDataset(train_x, train_y),
        batch_size=DEEP_PARAMS["batch_size"],
        shuffle=True,
        generator=generator,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=DEEP_PARAMS["learning_rate"])
    loss_function = nn.MSELoss()
    best_loss = np.inf
    best_state = deepcopy(model.state_dict())
    stale_epochs = 0

    for _ in range(max_epochs):
        model.train()
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            loss = loss_function(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            validation_loss = float(
                loss_function(model(validation_x), validation_y).item()
            )
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_state = deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= DEEP_PARAMS["early_stopping_patience"]:
                break

    model.load_state_dict(best_state)
    result = np.full(len(values), np.nan, dtype=float)
    predictable = np.flatnonzero(np.isfinite(windows).all(axis=1))
    prediction_x = torch.tensor(
        (windows[predictable] - mean) / scale, dtype=torch.float32
    )
    model.eval()
    with torch.no_grad():
        result[predictable] = (
            model(prediction_x).squeeze(1).cpu().numpy().astype(float) * scale + mean
        )
    return result


def _deep_predictions(
    values: pd.Series,
    valid: np.ndarray,
    is_test: np.ndarray,
    max_epochs: int,
) -> dict[str, np.ndarray]:
    torch.manual_seed(DEEP_PARAMS["seed"])
    np.random.seed(DEEP_PARAMS["seed"])
    windows, _ = _window_matrix(values.to_numpy(dtype=float))
    model_factories = {
        "NLinear": _NLinear,
        "DLinear": _DLinear,
        "PatchTST": _PatchTST,
    }
    predictions = {}
    for name, factory in model_factories.items():
        torch.manual_seed(DEEP_PARAMS["seed"])
        predictions[name] = _fit_deep_model(
            factory(), windows, values.to_numpy(dtype=float), valid, is_test, max_epochs
        )
    return predictions


def run_baselines(
    target_frame: pd.DataFrame,
    target: str,
    *,
    _max_epochs: int | None = None,
) -> pd.DataFrame:
    """Run every fixed baseline with a shared chronological tail split.

    ``_max_epochs`` is a private test-time runtime override.  Omitting it uses
    the fixed production maximum of 200 epochs.
    """
    frame = _validate_and_sort(target_frame, target)
    values, valid = _observed_values(frame)
    split_frame = pd.DataFrame({"date": frame["date"], "valid": valid})
    is_test = tail_split_mask(split_frame).to_numpy()
    if not is_test.any() or not (valid & ~is_test).any():
        raise ValueError("both training and test observations are required")

    max_epochs = DEEP_PARAMS["max_epochs"] if _max_epochs is None else _max_epochs
    if not isinstance(max_epochs, int) or max_epochs < 1:
        raise ValueError("_max_epochs must be a positive integer")

    features = build_lag_features(frame["date"], values)
    predictions = _statistical_predictions(values)
    predictions.update(_sklearn_predictions(features, values, valid, is_test))
    predictions.update(_deep_predictions(values, valid, is_test, max_epochs))

    if "scenario" in frame and frame["scenario"].notna().any():
        scenario = str(frame.loc[frame["scenario"].notna(), "scenario"].iloc[0])
    else:
        scenario = TARGET_META[target]["scenario"]
    split = np.where(is_test, "test", "train")
    rows = []
    for model in MODEL_ORDER:
        rows.append(
            pd.DataFrame(
                {
                    "date": frame.loc[valid, "date"].to_numpy(),
                    "target": target,
                    "scenario": scenario,
                    "model": model,
                    "y_true": frame.loc[valid, "y_true"].to_numpy(dtype=float),
                    "y_pred": predictions[model][valid],
                    "split": split[valid],
                }
            )
        )
    return pd.concat(rows, ignore_index=True)[OUTPUT_COLUMNS]
