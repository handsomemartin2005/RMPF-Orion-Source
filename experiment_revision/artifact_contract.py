"""Explicit CSV/JSON artifact and checksum contract shared by pipeline and plotting."""

from __future__ import annotations

import hashlib
from pathlib import Path


REQUIRED_ARTIFACTS = [
    "baseline_predictions.csv",
    "baseline_metrics.csv",
    "orion_tail_metrics.csv",
    "modality_predictions.csv",
    "modality_metrics_all.csv",
    "extreme_case_dates.csv",
    "extreme_case_metrics.csv",
    "historical_baseline_snapshot.csv",
    "metric_reconciliation.csv",
    "active_table_validation.csv",
    "method_parameters.csv",
    "source_input_manifest.csv",
    "experiment_config.json",
]

CONDITIONAL_ARTIFACTS = [
    "baseline_comparison_plot_data.csv",
    "extreme_multimodal_plot_data.csv",
]


def checksum_inputs(output_dir: Path) -> list[Path]:
    """Resolve the exact ordered allowlist and reject unknown CSV/JSON files."""
    output_dir = Path(output_dir)
    missing = [name for name in REQUIRED_ARTIFACTS if not (output_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"missing required artifacts: {missing}")

    allowed = set(REQUIRED_ARTIFACTS) | set(CONDITIONAL_ARTIFACTS)
    actual = {
        path.name
        for pattern in ("*.csv", "*.json")
        for path in output_dir.glob(pattern)
        if path.is_file()
    }
    unexpected = sorted(actual.difference(allowed))
    if unexpected:
        raise ValueError(f"unexpected CSV/JSON artifacts outside allowlist: {unexpected}")

    names = [*REQUIRED_ARTIFACTS]
    names.extend(
        name for name in CONDITIONAL_ARTIFACTS if (output_dir / name).is_file()
    )
    return [output_dir / name for name in names]


def write_checksums(output_dir: Path) -> Path:
    """Hash the explicit artifact allowlist in its declared deterministic order."""
    output_dir = Path(output_dir)
    entries = [
        f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}"
        for path in checksum_inputs(output_dir)
    ]
    checksum_path = output_dir / "checksums.sha256"
    checksum_path.write_text("\n".join(entries) + "\n", encoding="utf-8")
    return checksum_path
