import os
from pathlib import Path
from typing import Mapping


DEFAULT_SOURCE_ROOT = Path(__file__).resolve().parents[1]


def source_root_from_environment(
    environment: Mapping[str, str] | None = None,
) -> Path:
    """Return the configurable immutable source root without requiring it to exist."""
    values = os.environ if environment is None else environment
    configured = values.get("AGNO_PREDICTION_ROOT", "").strip()
    return Path(configured) if configured else DEFAULT_SOURCE_ROOT


SOURCE_ROOT = source_root_from_environment()
ORION_RUNS = {
    "y_agri": SOURCE_ROOT
    / "teamC_aurora/outputs/prediction/y_agri/pred_20260311_190359/fit_1step.csv",
    "y_resident": SOURCE_ROOT
    / "teamC_aurora/outputs/prediction/y_resident/pred_20260307_123508/fit_1step.csv",
    "y_proxy_industry": SOURCE_ROOT
    / "teamC_aurora/outputs/prediction/y_proxy_industry/pred_20260313_025516/fit_1step.csv",
}
MODALITY_ROOT = SOURCE_ROOT / "ABLATION/outputs/aurora_unified_ablation/modality"
TARGET_META = {
    "y_agri": {"scenario": "农业", "suffix": "agri"},
    "y_resident": {"scenario": "居民", "suffix": "resident"},
    "y_proxy_industry": {"scenario": "代理工商业", "suffix": "proxy_industry"},
}
MODALITY_RUNS = {
    "TS": "robust_aurora_ts_{suffix}",
    "TS+Text": "robust_aurora_ts_text_{suffix}",
    "TS+Cloud": "robust_aurora_ts_cloud_{suffix}",
    "TS+Text+Cloud": "robust_aurora_ts_text_cloud_{suffix}",
}

TRAINER_STATE_RUNS = {
    "y_agri": SOURCE_ROOT
    / "teamC_aurora/outputs/aurora_y_agri/checkpoint-6990/trainer_state.json",
    "y_resident": SOURCE_ROOT
    / "teamC_aurora/outputs/aurora_y_resident/checkpoint-5500/trainer_state.json",
    "y_proxy_industry": SOURCE_ROOT
    / "teamC_aurora/outputs/aurora_y_proxy_industry/checkpoint-2820/trainer_state.json",
}

TARGET_CONFIG_RUNS = {
    target: SOURCE_ROOT
    / "teamC_aurora/outputs"
    / f"aurora_{target}"
    / "config.json"
    for target in TARGET_META
}

PREDICTION_RUN_INFO = {
    target: path.parent / "run_info.json" for target, path in ORION_RUNS.items()
}
