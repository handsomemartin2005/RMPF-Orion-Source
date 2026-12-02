"""Deterministic, traceable evidence-artifact pipeline for the revision."""

from __future__ import annotations

import hashlib
import json
import platform
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import torch

from .artifact_contract import write_checksums
from .baselines import (
    BASELINE_PARAMS,
    DEEP_ARCHITECTURE_PARAMS,
    DEEP_PARAMS,
    MODEL_ORDER,
    baseline_method_table,
    run_baselines,
)
from .config import (
    MODALITY_ROOT,
    MODALITY_RUNS,
    ORION_RUNS,
    PREDICTION_RUN_INFO,
    SOURCE_ROOT,
    TARGET_CONFIG_RUNS,
    TARGET_META,
    TRAINER_STATE_RUNS,
)
from .evidence import load_modality_predictions, load_orion_predictions, load_target_frame
from .extreme import label_extremes
from .features import ML_FEATURE_SCHEMA
from .metrics import regression_metrics, tail_split_mask
from .validation import compare_on_common_dates


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_ROOT = PROJECT_ROOT / "artifacts" / "experiment_revision"
MANUSCRIPT_PATH = PROJECT_ROOT / "section" / "experiments.tex"
HISTORICAL_SNAPSHOT_PATH = ARTIFACT_ROOT / "historical_baseline_snapshot.csv"
TARGET_ORDER = list(TARGET_META)
MODALITY_ORDER = list(MODALITY_RUNS)
RANDOM_SEED = 42
TAIL_FRACTION = 0.20
TAIL_MIN_POINTS = 120
LEVEL_PERCENTILES = (5, 95)
CHANGE_PERCENTILE = 90
METRIC_COLUMNS = ["N", "MAE", "RMSE", "MAPE(%)"]


def _finite_prediction_rows(frame: pd.DataFrame, test_dates: pd.Index) -> pd.DataFrame:
    selected = frame.loc[pd.to_datetime(frame["date"]).isin(pd.to_datetime(test_dates))].copy()
    selected["date"] = pd.to_datetime(selected["date"], errors="raise")
    selected["y_true"] = pd.to_numeric(selected["y_true"], errors="coerce")
    selected["y_pred"] = pd.to_numeric(selected["y_pred"], errors="coerce")
    finite = np.isfinite(selected["y_true"].to_numpy(dtype=float)) & np.isfinite(
        selected["y_pred"].to_numpy(dtype=float)
    )
    return selected.loc[finite].copy()


def _metric_table(frame: pd.DataFrame, model_order: list[str]) -> pd.DataFrame:
    rows = []
    for model in model_order:
        group = frame.loc[frame["model"].eq(model)]
        if group.empty:
            raise ValueError(f"no comparison rows for model {model}")
        metrics = regression_metrics(group["y_true"], group["y_pred"])
        if metrics["N"] <= 0:
            raise ValueError(f"no finite metric pairs for model {model}")
        rows.append(
            {
                "target": str(group["target"].iloc[0]),
                "scenario": str(group["scenario"].iloc[0]),
                "model": model,
                **metrics,
            }
        )
    return pd.DataFrame(rows)[["target", "scenario", "model", *METRIC_COLUMNS]]


def align_baseline_orion(
    baseline_predictions: pd.DataFrame,
    orion_predictions: pd.DataFrame,
    test_dates: pd.Index,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Align every baseline and Orion on one finite tail-date intersection."""
    baseline = baseline_predictions
    if "split" in baseline:
        baseline = baseline.loc[baseline["split"].eq("test")]
    baseline = _finite_prediction_rows(baseline, test_dates)
    orion = _finite_prediction_rows(orion_predictions, test_dates)
    compared = compare_on_common_dates(
        [baseline.loc[baseline["model"].eq(model)] for model in baseline["model"].drop_duplicates()]
        + [orion]
    )
    order = [model for model in MODEL_ORDER if model in set(compared["model"])]
    order += [
        model
        for model in baseline["model"].drop_duplicates()
        if model not in order and model != "RMPF-Orion"
    ]
    baseline_metrics = _metric_table(compared, order)
    orion_metrics = _metric_table(compared, ["RMPF-Orion"])
    compared["split"] = "test"
    compared = compared.sort_values(["date", "model"], kind="stable").reset_index(drop=True)
    return compared, baseline_metrics, orion_metrics


def _add_ts_improvements(metrics: pd.DataFrame) -> pd.DataFrame:
    result = metrics.copy()
    ts = result.loc[result["model"].eq("TS")]
    if len(ts) != 1:
        raise ValueError("each modality comparison requires exactly one TS metric row")
    for metric in ("MAE", "RMSE", "MAPE(%)"):
        denominator = float(ts.iloc[0][metric])
        column = f"{metric}_improvement_vs_TS(%)"
        result[column] = (
            (denominator - result[metric]) / denominator * 100.0
            if denominator != 0.0
            else np.nan
        )
    return result


def align_modality_evidence(
    modality_frames: list[pd.DataFrame],
    test_dates: pd.Index,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Align four modalities and label their common truth series exactly once."""
    if len(modality_frames) != len(MODALITY_ORDER):
        raise ValueError(f"expected {len(MODALITY_ORDER)} modality frames")
    finite_frames = [_finite_prediction_rows(frame, test_dates) for frame in modality_frames]
    compared = compare_on_common_dates(finite_frames)
    present = set(compared["model"])
    if present != set(MODALITY_ORDER):
        raise ValueError(f"unexpected modality models: {sorted(present)}")

    truth = (
        compared.sort_values(["date", "model"], kind="stable")
        .drop_duplicates("date")[["date", "target", "scenario", "y_true"]]
        .reset_index(drop=True)
    )
    labeled_truth = label_extremes(truth)
    flag_columns = ["date", "extreme_level", "extreme_change", "is_extreme", "extreme_reason"]
    compared = compared.merge(labeled_truth[flag_columns], on="date", validate="many_to_one")
    compared = compared.sort_values(["date", "model"], kind="stable").reset_index(drop=True)

    full_metrics = _add_ts_improvements(_metric_table(compared, MODALITY_ORDER))
    extreme_predictions = compared.loc[compared["is_extreme"]]
    if extreme_predictions.empty:
        raise ValueError("truth-defined extreme subset is empty")
    extreme_metrics = _add_ts_improvements(
        _metric_table(extreme_predictions, MODALITY_ORDER)
    )
    extreme_dates = labeled_truth.loc[labeled_truth["is_extreme"]].copy()
    return compared, full_metrics, extreme_dates, extreme_metrics


def _strip_latex(value: str) -> str:
    previous = None
    cleaned = value.strip()
    while cleaned != previous:
        previous = cleaned
        cleaned = re.sub(r"\\(?:textbf|emph)\{([^{}]*)\}", r"\1", cleaned)
    return cleaned.strip()


def parse_manuscript_baselines(path: Path = MANUSCRIPT_PATH) -> pd.DataFrame:
    """Parse the legacy six-cell MAE/MAPE table format for compatibility only."""
    lines = path.read_text(encoding="utf-8").splitlines()
    label_index = next(
        (index for index, line in enumerate(lines) if r"\label{tab:baseline_compare}" in line),
        None,
    )
    if label_index is None:
        raise ValueError("baseline comparison table label was not found")

    rows = []
    known_models = set(MODEL_ORDER) | {"RMPF-Orion"}
    target_metrics = [
        ("y_agri", "MAE"),
        ("y_agri", "MAPE(%)"),
        ("y_resident", "MAE"),
        ("y_resident", "MAPE(%)"),
        ("y_proxy_industry", "MAE"),
        ("y_proxy_industry", "MAPE(%)"),
    ]
    for index in range(label_index + 1, len(lines)):
        line = lines[index]
        if r"\end{table}" in line:
            break
        if "&" not in line:
            continue
        cells = [_strip_latex(cell) for cell in line.split("&")]
        model = cells[0]
        if model not in known_models:
            continue
        values = []
        for cell in cells[1:]:
            match = re.search(r"[-+]?\d+(?:\.\d+)?", cell)
            if match:
                values.append(float(match.group(0)))
        if len(values) != 6:
            raise ValueError(f"expected six metrics for {model} on line {index + 1}")
        for (target, metric), value in zip(target_metrics, values):
            rows.append(
                {
                    "target": target,
                    "scenario": TARGET_META[target]["scenario"],
                    "model": model,
                    "metric": metric,
                    "manuscript_value": value,
                    "source_path": str(path),
                    "source_line": index + 1,
                }
            )
    parsed = pd.DataFrame(rows)
    if parsed.empty:
        raise ValueError("baseline comparison table contains no recognized metric rows")
    if parsed.duplicated(["target", "model", "metric"]).any():
        raise ValueError("baseline comparison table contains duplicate metric keys")
    return parsed


def _canonical_active_model(cell: str) -> str:
    model = _strip_latex(cell)
    if model.startswith("RMPF-Orion"):
        return "RMPF-Orion"
    return model


def parse_active_baseline_table(path: Path = MANUSCRIPT_PATH) -> pd.DataFrame:
    """Parse the active 14-row, nine-metric baseline table with cell coordinates."""
    path = Path(path)
    lines = path.read_text(encoding="utf-8").splitlines()
    label_index = next(
        (index for index, line in enumerate(lines) if r"\label{tab:baseline_compare}" in line),
        None,
    )
    if label_index is None:
        raise ValueError("active baseline comparison table label was not found")

    known_models = set(MODEL_ORDER) | {"RMPF-Orion"}
    target_metrics = [
        (target, metric)
        for target in ("y_agri", "y_resident", "y_proxy_industry")
        for metric in ("MAE", "RMSE", "MAPE(%)")
    ]
    rows = []
    for index in range(label_index + 1, len(lines)):
        line = lines[index]
        if r"\end{table" in line:
            break
        if "&" not in line:
            continue
        cells = line.split("&")
        model = _canonical_active_model(cells[0])
        if model not in known_models:
            continue
        values = []
        for cell in cells[1:]:
            match = re.search(r"[-+]?\d+(?:\.\d+)?", _strip_latex(cell))
            if match:
                values.append(float(match.group(0)))
        if len(values) != 9:
            raise ValueError(
                f"expected nine active-table metrics for {model} on line {index + 1}"
            )
        for cell_index, ((target, metric), value) in enumerate(
            zip(target_metrics, values), start=1
        ):
            rows.append(
                {
                    "target": target,
                    "scenario": TARGET_META[target]["scenario"],
                    "model": model,
                    "metric": metric,
                    "active_value": value,
                    "source_path": str(path),
                    "source_line": index + 1,
                    "source_cell_index": cell_index,
                    "source_coordinate": f"line {index + 1}, metric cell {cell_index}",
                }
            )
    parsed = pd.DataFrame(rows)
    expected = (len(MODEL_ORDER) + 1) * 3 * 3
    if len(parsed) != expected:
        raise ValueError(f"parsed {len(parsed)} active-table cells; expected {expected}")
    if parsed.duplicated(["target", "model", "metric"]).any():
        raise ValueError("active baseline table contains duplicate metric keys")
    return parsed


def load_historical_baseline_snapshot(
    path: Path = HISTORICAL_SNAPSHOT_PATH,
) -> pd.DataFrame:
    """Read, validate, and reshape the immutable pre-revision snapshot."""
    path = Path(path)
    required = {
        "method",
        "target",
        "scenario",
        "MAE",
        "MAPE(%)",
        "original_source_identity",
        "original_source_line",
        "provenance_note",
    }
    snapshot = pd.read_csv(path)
    missing = required.difference(snapshot.columns)
    if missing:
        raise ValueError(f"historical snapshot lacks columns: {sorted(missing)}")
    if len(snapshot) != (len(MODEL_ORDER) + 1) * 3:
        raise ValueError("historical snapshot must contain exactly 42 method-target rows")
    if snapshot.duplicated(["method", "target"]).any():
        raise ValueError("historical snapshot contains duplicate method-target rows")
    if not snapshot["provenance_note"].str.contains(
        "Frozen from pre-revision metric_reconciliation", regex=False
    ).all():
        raise ValueError("historical snapshot lacks immutable freeze provenance")

    snapshot = snapshot.copy()
    snapshot["snapshot_source_line"] = np.arange(len(snapshot), dtype=int) + 2
    long = snapshot.melt(
        id_vars=[
            "method",
            "target",
            "scenario",
            "original_source_identity",
            "original_source_line",
            "provenance_note",
            "snapshot_source_line",
        ],
        value_vars=["MAE", "MAPE(%)"],
        var_name="metric",
        value_name="historical_value",
    ).rename(columns={"method": "model", "snapshot_source_line": "source_line"})
    long["historical_value"] = pd.to_numeric(long["historical_value"], errors="raise")
    long["source_path"] = str(path)
    long["comparison_identity"] = (
        "historical baseline snapshot frozen before manuscript rewrite"
    )
    return long


def validate_active_baseline_table(
    active_cells: pd.DataFrame,
    baseline_metrics: pd.DataFrame,
    orion_metrics: pd.DataFrame,
) -> pd.DataFrame:
    """Compare all 126 active table cells with regenerated metric artifacts."""
    generated = pd.concat([baseline_metrics, orion_metrics], ignore_index=True)
    generated = generated.melt(
        id_vars=["target", "scenario", "model", "N"],
        value_vars=["MAE", "RMSE", "MAPE(%)"],
        var_name="metric",
        value_name="regenerated_value",
    )
    merged = active_cells.merge(
        generated[["target", "model", "metric", "N", "regenerated_value"]],
        on=["target", "model", "metric"],
        how="left",
        validate="one_to_one",
    )
    if merged[["N", "regenerated_value"]].isna().any().any():
        raise ValueError("active table contains unmatched generated metric cells")
    merged["regenerated_rounded"] = merged["regenerated_value"].round(2)
    merged["difference"] = (
        merged["active_value"] - merged["regenerated_rounded"]
    ).round(2)
    merged["abs_difference"] = merged["difference"].abs()
    merged["passes"] = merged["abs_difference"].le(0.01 + 1e-12)
    return merged[
        [
            "target",
            "scenario",
            "model",
            "metric",
            "N",
            "active_value",
            "regenerated_value",
            "regenerated_rounded",
            "difference",
            "abs_difference",
            "passes",
            "source_path",
            "source_line",
            "source_cell_index",
            "source_coordinate",
        ]
    ]


def _source_manifest_row(
    path: Path, role: str, target: str, variant: str
) -> dict[str, object]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    try:
        relative = path.relative_to(SOURCE_ROOT).as_posix()
    except ValueError as exc:
        raise ValueError(f"source input is outside configured source root: {path}") from exc
    return {
        "relative_identity": relative,
        "role": role,
        "target": target,
        "variant": variant,
        "chosen_path": str(path),
        "byte_size": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def build_source_input_manifest() -> pd.DataFrame:
    """Hash every prediction and external provenance record consumed by the paper."""
    rows = []
    for target in TARGET_ORDER:
        rows.append(
            _source_manifest_row(
                ORION_RUNS[target], "orion_fit_prediction", target, "RMPF-Orion"
            )
        )
    for target in TARGET_ORDER:
        for modality in MODALITY_ORDER:
            path = (
                MODALITY_ROOT
                / MODALITY_RUNS[modality].format(suffix=TARGET_META[target]["suffix"])
                / "fit_1step.csv"
            )
            rows.append(
                _source_manifest_row(
                    path, "modality_fit_prediction", target, modality
                )
            )
    for target in TARGET_ORDER:
        rows.extend(
            [
                _source_manifest_row(
                    PREDICTION_RUN_INFO[target],
                    "prediction_run_info",
                    target,
                    "selected prediction run",
                ),
                _source_manifest_row(
                    TARGET_CONFIG_RUNS[target],
                    "target_checkpoint_config",
                    target,
                    "selected target architecture config",
                ),
                _source_manifest_row(
                    TRAINER_STATE_RUNS[target],
                    "trainer_state",
                    target,
                    TRAINER_STATE_RUNS[target].parent.name,
                ),
            ]
        )
    manifest = pd.DataFrame(rows)
    if len(manifest) != 24 or manifest["relative_identity"].duplicated().any():
        raise ValueError("source manifest must contain 24 unique relative identities")
    return manifest


def reconciliation_explanation(model: str, exceeds_threshold: bool) -> str:
    """Describe the protocol/implementation provenance of a rounded discrepancy."""
    if not exceeds_threshold:
        return "Consistent within 0.01 after rounding."
    if model == "RMPF-Orion":
        return (
            "The current immutable fit_1step output evaluated on the finite common-date "
            "chronological tail differs from the frozen historical snapshot; use the regenerated value."
        )
    if model in {"NLinear", "DLinear", "PatchTST"}:
        return (
            "Deterministic compact-reference retraining with the fixed 200-epoch maximum "
            "and common-date tail evaluation differs from the frozen historical snapshot; use the regenerated value."
        )
    return (
        "The current fixed-protocol implementation on immutable observed targets and the "
        "finite common-date chronological tail differs from the frozen historical snapshot; use the regenerated value."
    )


def reconcile_metrics(
    baseline_metrics: pd.DataFrame,
    orion_metrics: pd.DataFrame,
    snapshot_path: Path = HISTORICAL_SNAPSHOT_PATH,
) -> pd.DataFrame:
    historical = load_historical_baseline_snapshot(snapshot_path)
    expected = (len(MODEL_ORDER) + 1) * 3 * 2
    if len(historical) != expected:
        raise ValueError(
            f"loaded {len(historical)} historical metrics; expected {expected} for reconciliation"
        )
    regenerated = pd.concat([baseline_metrics, orion_metrics], ignore_index=True)
    regenerated = regenerated.melt(
        id_vars=["target", "scenario", "model", "N"],
        value_vars=["MAE", "MAPE(%)"],
        var_name="metric",
        value_name="regenerated_value",
    )
    merged = historical.merge(
        regenerated[["target", "model", "metric", "N", "regenerated_value"]],
        on=["target", "model", "metric"],
        how="left",
        validate="one_to_one",
    )
    if merged[["N", "regenerated_value"]].isna().any().any():
        raise ValueError("historical reconciliation contains unmatched regenerated metrics")
    merged["regenerated_rounded"] = merged["regenerated_value"].round(2)
    merged["rounded_difference"] = (
        merged["regenerated_rounded"] - merged["historical_value"]
    ).round(2)
    merged["abs_rounded_difference"] = merged["rounded_difference"].abs()
    merged["exceeds_0_01"] = merged["abs_rounded_difference"].gt(0.01 + 1e-12)
    merged["explanation"] = merged.apply(
        lambda row: reconciliation_explanation(
            str(row["model"]), bool(row["exceeds_0_01"])
        ),
        axis=1,
    )
    columns = [
        "target",
        "scenario",
        "model",
        "metric",
        "N",
        "historical_value",
        "regenerated_value",
        "regenerated_rounded",
        "rounded_difference",
        "abs_rounded_difference",
        "exceeds_0_01",
        "explanation",
        "comparison_identity",
        "source_path",
        "source_line",
        "original_source_identity",
        "original_source_line",
        "provenance_note",
    ]
    return merged[columns]


def _target_test_dates(target_frame: pd.DataFrame) -> pd.Index:
    truth = pd.to_numeric(target_frame["y_true"], errors="coerce")
    observed = (
        pd.to_numeric(target_frame["is_observed"], errors="coerce").fillna(0).ne(0)
        if "is_observed" in target_frame
        else pd.Series(True, index=target_frame.index)
    )
    valid = np.isfinite(truth.to_numpy(dtype=float)) & observed.to_numpy(dtype=bool)
    mask = tail_split_mask(
        pd.DataFrame({"date": target_frame["date"], "valid": valid}),
        fraction=TAIL_FRACTION,
        min_points=TAIL_MIN_POINTS,
    )
    return pd.Index(pd.to_datetime(target_frame.loc[mask, "date"]).sort_values())


def _write_csv(frame: pd.DataFrame, path: Path, sort_columns: list[str]) -> None:
    output = frame.sort_values(sort_columns, kind="stable").reset_index(drop=True).copy()
    if "date" in output:
        output["date"] = pd.to_datetime(output["date"]).dt.strftime("%Y-%m-%d")
    output.to_csv(path, index=False, encoding="utf-8", float_format="%.10g")


def _configuration(
    reconciliation: pd.DataFrame,
    active_validation: pd.DataFrame,
    source_manifest: pd.DataFrame,
) -> dict:
    if "source_path" not in reconciliation or reconciliation.empty:
        raise ValueError("historical reconciliation provenance is required for configuration")
    if "source_line" not in active_validation or active_validation.empty:
        raise ValueError("active table source lines are required for configuration")
    active_lines = pd.to_numeric(active_validation["source_line"], errors="raise")
    active_line_range = f"{int(active_lines.min())}-{int(active_lines.max())}"
    historical_sources = reconciliation["source_path"].drop_duplicates().tolist()
    if len(historical_sources) != 1:
        raise ValueError("historical reconciliation must reference exactly one snapshot")
    modality_sources = {
        target: {
            modality: str(
                MODALITY_ROOT
                / pattern.format(suffix=TARGET_META[target]["suffix"])
                / "fit_1step.csv"
            )
            for modality, pattern in MODALITY_RUNS.items()
        }
        for target in TARGET_ORDER
    }
    return {
        "random_seed": RANDOM_SEED,
        "source_paths": {
            "immutable_source_root": str(SOURCE_ROOT),
            "source_root_environment_variable": "AGNO_PREDICTION_ROOT",
            "orion_predictions": {target: str(path) for target, path in ORION_RUNS.items()},
            "modality_predictions": modality_sources,
            "historical_snapshot_source": historical_sources[0],
            "current_table_source": str(MANUSCRIPT_PATH),
            "current_table_lines": active_line_range,
            "current_table_label": "tab:baseline_compare",
            "source_input_manifest": str(ARTIFACT_ROOT / "source_input_manifest.csv"),
        },
        "source_input_manifest_rows": int(len(source_manifest)),
        "pipeline_execution_environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "torch": torch.__version__,
        },
        "protocol": {
            "tail_fraction": TAIL_FRACTION,
            "tail_min_points": TAIL_MIN_POINTS,
            "split": "chronological latest valid observed target rows",
            "baseline_orion_alignment": "finite common date intersection per target within tail-test mask across all 13 baselines and RMPF-Orion",
            "modality_alignment": "finite common date intersection per target within tail-test mask across all four modality variants",
            "mape_formula": "mean(abs(pred-true)/(abs(true)+1e-8))*100",
            "random_shuffle_test": False,
        },
        "extreme_thresholds": {
            "level_percentiles": list(LEVEL_PERCENTILES),
            "absolute_relative_change_percentile": CHANGE_PERCENTILE,
            "union_rule": "extreme_level OR extreme_change",
            "threshold_population": "already-selected common modality test truth rows, separately per target",
            "external_event_labels_used": False,
        },
        "baseline_parameters": BASELINE_PARAMS,
        "ml_feature_schema": ML_FEATURE_SCHEMA,
        "deep_training_parameters": DEEP_PARAMS,
        "deep_architecture_parameters": DEEP_ARCHITECTURE_PARAMS,
        "model_order": MODEL_ORDER,
        "modality_order": MODALITY_ORDER,
        "targets": TARGET_ORDER,
    }


def run_pipeline(output_dir: Path = ARTIFACT_ROOT) -> dict[str, Path]:
    """Generate every numeric evidence artifact from immutable source predictions."""
    started = time.perf_counter()
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    historical_snapshot_path = output_dir / "historical_baseline_snapshot.csv"
    if not historical_snapshot_path.is_file():
        raise FileNotFoundError(
            "immutable historical snapshot must exist before pipeline execution: "
            f"{historical_snapshot_path}"
        )
    historical_snapshot_hash = hashlib.sha256(
        historical_snapshot_path.read_bytes()
    ).hexdigest()
    baseline_prediction_parts = []
    baseline_metric_parts = []
    orion_metric_parts = []
    modality_prediction_parts = []
    modality_metric_parts = []
    extreme_date_parts = []
    extreme_metric_parts = []

    for target in TARGET_ORDER:
        print(f"[{target}] loading evidence", flush=True)
        target_frame = load_target_frame(target)
        test_dates = _target_test_dates(target_frame)
        print(f"[{target}] running 13 baselines on {len(test_dates)} tail rows", flush=True)
        baseline_raw = run_baselines(target_frame, target)
        aligned, baseline_metrics, orion_metrics = align_baseline_orion(
            baseline_raw, load_orion_predictions(target), test_dates
        )
        baseline_prediction_parts.append(aligned)
        baseline_metric_parts.append(baseline_metrics)
        orion_metric_parts.append(orion_metrics)

        modality_frames = [
            load_modality_predictions(target, modality) for modality in MODALITY_ORDER
        ]
        modality, modality_metrics, extreme_dates, extreme_metrics = align_modality_evidence(
            modality_frames, test_dates
        )
        modality_prediction_parts.append(modality)
        modality_metric_parts.append(modality_metrics)
        extreme_date_parts.append(extreme_dates)
        extreme_metric_parts.append(extreme_metrics)

    baseline_predictions = pd.concat(baseline_prediction_parts, ignore_index=True)
    baseline_metrics = pd.concat(baseline_metric_parts, ignore_index=True)
    orion_metrics = pd.concat(orion_metric_parts, ignore_index=True)
    modality_predictions = pd.concat(modality_prediction_parts, ignore_index=True)
    modality_metrics = pd.concat(modality_metric_parts, ignore_index=True)
    extreme_dates = pd.concat(extreme_date_parts, ignore_index=True)
    extreme_metrics = pd.concat(extreme_metric_parts, ignore_index=True)
    reconciliation = reconcile_metrics(
        baseline_metrics, orion_metrics, historical_snapshot_path
    )
    active_cells = parse_active_baseline_table(MANUSCRIPT_PATH)
    active_validation = validate_active_baseline_table(
        active_cells, baseline_metrics, orion_metrics
    )
    if not active_validation["passes"].all():
        failed = active_validation.loc[
            ~active_validation["passes"],
            ["model", "target", "metric", "difference", "source_coordinate"],
        ]
        raise ValueError(
            "active manuscript baseline table does not match generated metrics: "
            f"{failed.head(5).to_dict(orient='records')}"
        )
    source_manifest = build_source_input_manifest()
    method_parameters = baseline_method_table()

    paths = {
        "baseline_predictions": output_dir / "baseline_predictions.csv",
        "baseline_metrics": output_dir / "baseline_metrics.csv",
        "orion_tail_metrics": output_dir / "orion_tail_metrics.csv",
        "modality_predictions": output_dir / "modality_predictions.csv",
        "modality_metrics_all": output_dir / "modality_metrics_all.csv",
        "extreme_case_dates": output_dir / "extreme_case_dates.csv",
        "extreme_case_metrics": output_dir / "extreme_case_metrics.csv",
        "metric_reconciliation": output_dir / "metric_reconciliation.csv",
        "active_table_validation": output_dir / "active_table_validation.csv",
        "method_parameters": output_dir / "method_parameters.csv",
        "source_input_manifest": output_dir / "source_input_manifest.csv",
        "experiment_config": output_dir / "experiment_config.json",
    }
    _write_csv(baseline_predictions, paths["baseline_predictions"], ["target", "date", "model"])
    _write_csv(baseline_metrics, paths["baseline_metrics"], ["target", "model"])
    _write_csv(orion_metrics, paths["orion_tail_metrics"], ["target", "model"])
    _write_csv(modality_predictions, paths["modality_predictions"], ["target", "date", "model"])
    _write_csv(modality_metrics, paths["modality_metrics_all"], ["target", "model"])
    _write_csv(extreme_dates, paths["extreme_case_dates"], ["target", "date"])
    _write_csv(extreme_metrics, paths["extreme_case_metrics"], ["target", "model"])
    _write_csv(reconciliation, paths["metric_reconciliation"], ["target", "model", "metric"])
    _write_csv(
        active_validation,
        paths["active_table_validation"],
        ["target", "model", "metric"],
    )
    _write_csv(method_parameters, paths["method_parameters"], ["method"])
    _write_csv(
        source_manifest,
        paths["source_input_manifest"],
        ["role", "target", "relative_identity"],
    )
    paths["experiment_config"].write_text(
        json.dumps(
            _configuration(reconciliation, active_validation, source_manifest),
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    if hashlib.sha256(historical_snapshot_path.read_bytes()).hexdigest() != historical_snapshot_hash:
        raise RuntimeError("immutable historical baseline snapshot changed during pipeline run")
    paths["checksums"] = write_checksums(output_dir)
    elapsed = time.perf_counter() - started
    print(f"pipeline complete in {elapsed:.1f} seconds", flush=True)
    return paths


if __name__ == "__main__":
    run_pipeline()
