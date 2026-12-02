"""Build publication figures exclusively from frozen experiment artifacts."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

from .artifact_contract import write_checksums


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = PROJECT_ROOT / "artifacts" / "experiment_revision"
FIGURE_DIR = PROJECT_ROOT / "figure"

TARGET_ORDER = ["y_agri", "y_proxy_industry", "y_resident"]
BASELINE_MODELS = ["Observed", "RMPF-Orion", "Naive-last", "Ridge", "NLinear"]
PREDICTED_BASELINE_MODELS = BASELINE_MODELS[1:]
MODALITY_MODELS = ["TS", "TS+Text", "TS+Cloud", "TS+Text+Cloud"]

SCENARIO_TITLES = {
    "y_agri": "农业购电场景",
    "y_proxy_industry": "代理工商业购电场景",
    "y_resident": "居民购电场景",
}

BASELINE_STYLES = {
    "Observed": {"color": "#202020", "linestyle": "-", "linewidth": 1.55},
    "RMPF-Orion": {"color": "#D55E00", "linestyle": "-", "linewidth": 1.45},
    "Naive-last": {"color": "#8A8A8A", "linestyle": "--", "linewidth": 1.05},
    "Ridge": {"color": "#0072B2", "linestyle": "-.", "linewidth": 1.05},
    "NLinear": {"color": "#009E73", "linestyle": ":", "linewidth": 1.25},
}

MODALITY_STYLES = {
    "TS": {"color": "#3C5488", "alpha": 0.96, "edgecolor": "#24355C"},
    "TS+Text": {"color": "#A8C5E5", "alpha": 0.72, "edgecolor": "#6B93BC"},
    "TS+Cloud": {"color": "#F4C99D", "alpha": 0.72, "edgecolor": "#D9A36C"},
    "TS+Text+Cloud": {
        "color": "#E64B35",
        "alpha": 0.96,
        "edgecolor": "#9E3023",
    },
}


def _configure_fonts() -> str:
    installed = {entry.name for entry in font_manager.fontManager.ttflist}
    candidates = [
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "Arial Unicode MS",
        "DejaVu Sans",
    ]
    selected = next(name for name in candidates if name in installed)
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [selected, "Microsoft YaHei", "SimHei", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    return selected


def _require_columns(frame: pd.DataFrame, columns: Iterable[str], name: str) -> None:
    missing = sorted(set(columns).difference(frame.columns))
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def build_baseline_plot_data(
    artifact_dir: Path = ARTIFACT_DIR,
    output_path: Path | None = None,
) -> pd.DataFrame:
    """Select the final 120 dates shared by the five displayed series."""

    artifact_dir = Path(artifact_dir)
    source_path = artifact_dir / "baseline_predictions.csv"
    source = pd.read_csv(source_path, parse_dates=["date"])
    required = ["date", "target", "scenario", "model", "y_true", "y_pred"]
    _require_columns(source, required, source_path.name)
    source = source.loc[source["model"].isin(PREDICTED_BASELINE_MODELS), required].copy()

    if source.duplicated(["target", "date", "model"]).any():
        raise ValueError("baseline_predictions.csv has duplicate target/date/model rows")

    frames: list[pd.DataFrame] = []
    for target in TARGET_ORDER:
        target_source = source.loc[source["target"].eq(target)].copy()
        missing_models = sorted(
            set(PREDICTED_BASELINE_MODELS).difference(target_source["model"].unique())
        )
        if missing_models:
            raise ValueError(f"{target} is missing baseline models: {missing_models}")

        date_sets = [
            set(target_source.loc[target_source["model"].eq(model), "date"])
            for model in PREDICTED_BASELINE_MODELS
        ]
        common_dates = sorted(set.intersection(*date_sets))
        if len(common_dates) < 120:
            raise ValueError(f"{target} has only {len(common_dates)} common dates; 120 required")
        selected_dates = common_dates[-120:]
        selected = target_source.loc[target_source["date"].isin(selected_dates)].copy()

        truth_range = selected.groupby("date")["y_true"].agg(lambda values: values.max() - values.min())
        if (truth_range > 1e-6).any():
            raise ValueError(f"{target} has inconsistent y_true across baseline models")

        observed = selected.loc[
            selected["model"].eq("RMPF-Orion"),
            ["date", "target", "scenario", "y_true"],
        ].copy()
        observed["model"] = "Observed"
        observed["y_pred"] = observed["y_true"]
        frames.extend([selected, observed])

    plot_data = pd.concat(frames, ignore_index=True)
    plot_data["model"] = pd.Categorical(
        plot_data["model"], categories=BASELINE_MODELS, ordered=True
    )
    plot_data = plot_data.sort_values(["target", "date", "model"]).reset_index(drop=True)
    plot_data["model"] = plot_data["model"].astype("object")
    plot_data["date"] = plot_data["date"].dt.strftime("%Y-%m-%d")

    output_path = Path(output_path or artifact_dir / "baseline_comparison_plot_data.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plot_data.to_csv(output_path, index=False)
    return plot_data


def build_extreme_plot_data(
    artifact_dir: Path = ARTIFACT_DIR,
    output_path: Path | None = None,
) -> pd.DataFrame:
    """Combine full-test and extreme-subset metric artifacts without recomputation."""

    artifact_dir = Path(artifact_dir)
    frames: list[pd.DataFrame] = []
    columns: list[str] | None = None
    for evaluation, filename in (
        ("Full test", "modality_metrics_all.csv"),
        ("Extreme subset", "extreme_case_metrics.csv"),
    ):
        source_path = artifact_dir / filename
        frame = pd.read_csv(source_path)
        _require_columns(
            frame,
            ["target", "scenario", "model", "N", "MAE", "RMSE", "MAPE(%)"],
            filename,
        )
        if columns is None:
            columns = frame.columns.tolist()
        elif frame.columns.tolist() != columns:
            raise ValueError("full-test and extreme metric schemas differ")
        if frame.duplicated(["target", "model"]).any():
            raise ValueError(f"{filename} has duplicate target/model rows")
        if set(frame["target"]) != set(TARGET_ORDER):
            raise ValueError(f"{filename} does not contain the exact target set")
        if set(frame["model"]) != set(MODALITY_MODELS):
            raise ValueError(f"{filename} does not contain the exact modality model set")
        frame.insert(0, "evaluation", evaluation)
        frames.append(frame)

    plot_data = pd.concat(frames, ignore_index=True)
    target_order = {target: index for index, target in enumerate(TARGET_ORDER)}
    evaluation_order = {"Full test": 0, "Extreme subset": 1}
    model_order = {model: index for index, model in enumerate(MODALITY_MODELS)}
    plot_data = plot_data.sort_values(
        ["target", "evaluation", "model"],
        key=lambda values: values.map(
            target_order
            if values.name == "target"
            else evaluation_order
            if values.name == "evaluation"
            else model_order
        ),
    ).reset_index(drop=True)

    output_path = Path(output_path or artifact_dir / "extreme_multimodal_plot_data.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plot_data.to_csv(output_path, index=False)
    return plot_data


def _save_figure(fig: plt.Figure, png_path: Path, pdf_path: Path) -> None:
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=360, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def build_baseline_figure(
    plot_data: pd.DataFrame,
    figure_dir: Path = FIGURE_DIR,
) -> tuple[Path, Path]:
    """Render the three-panel final-120-date baseline comparison."""

    _configure_fonts()
    figure_dir = Path(figure_dir)
    png_path = figure_dir / "baseline_comparison_by_scenario.png"
    pdf_path = figure_dir / "baseline_comparison_by_scenario.pdf"

    data = plot_data.copy()
    data["date"] = pd.to_datetime(data["date"])
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 6.55), sharex=True, sharey=False)
    panel_labels = ["(a)", "(b)", "(c)"]
    handles = []

    for axis, target, panel_label in zip(axes, TARGET_ORDER, panel_labels):
        target_data = data.loc[data["target"].eq(target)]
        for model in BASELINE_MODELS:
            line_data = target_data.loc[target_data["model"].eq(model)].sort_values("date")
            (line,) = axis.plot(
                line_data["date"],
                line_data["y_pred"],
                label=model,
                zorder=5 if model in {"Observed", "RMPF-Orion"} else 3,
                **BASELINE_STYLES[model],
            )
            if len(handles) < len(BASELINE_MODELS):
                handles.append(line)
        axis.set_title(SCENARIO_TITLES[target], fontsize=10.5, pad=5, fontweight="semibold")
        axis.set_ylabel("Load", fontsize=9)
        axis.grid(axis="y", color="#D9D9D9", linewidth=0.55, alpha=0.7)
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(axis="both", labelsize=8)
        axis.text(
            -0.085,
            1.04,
            panel_label,
            transform=axis.transAxes,
            fontsize=10,
            fontweight="bold",
            va="bottom",
        )
        axis.margins(x=0.008)

    locator = mdates.AutoDateLocator(minticks=4, maxticks=7)
    axes[-1].xaxis.set_major_locator(locator)
    axes[-1].xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    axes[-1].set_xlabel("Date", fontsize=9)
    fig.legend(
        handles,
        BASELINE_MODELS,
        loc="upper center",
        ncol=5,
        frameon=False,
        fontsize=8.2,
        handlelength=2.5,
        columnspacing=1.25,
        bbox_to_anchor=(0.5, 0.993),
    )
    fig.subplots_adjust(left=0.105, right=0.985, top=0.93, bottom=0.085, hspace=0.34)
    _save_figure(fig, png_path, pdf_path)
    return png_path, pdf_path


def build_extreme_figure(
    plot_data: pd.DataFrame,
    figure_dir: Path = FIGURE_DIR,
) -> tuple[Path, Path]:
    """Render honest full-test versus extreme-subset MAPE comparisons."""

    _configure_fonts()
    figure_dir = Path(figure_dir)
    png_path = figure_dir / "extreme_multimodal_comparison.png"
    pdf_path = figure_dir / "extreme_multimodal_comparison.pdf"

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.35), sharey=False)
    x = np.arange(2, dtype=float)
    bar_width = 0.18
    offsets = np.array([-1.5, -0.5, 0.5, 1.5]) * bar_width
    handles = []

    for axis, target, panel_label in zip(axes, TARGET_ORDER, ["(a)", "(b)", "(c)"]):
        target_data = plot_data.loc[plot_data["target"].eq(target)]
        counts = {
            evaluation: int(
                target_data.loc[target_data["evaluation"].eq(evaluation), "N"].iloc[0]
            )
            for evaluation in ("Full test", "Extreme subset")
        }
        axis.axvspan(0.5, 1.5, color="#F2F2F2", zorder=0)
        axis.axvline(0.5, color="#C8C8C8", linewidth=0.65, zorder=1)

        for offset, model in zip(offsets, MODALITY_MODELS):
            rows = (
                target_data.loc[target_data["model"].eq(model)]
                .set_index("evaluation")
                .loc[["Full test", "Extreme subset"]]
            )
            values = rows["MAPE(%)"].to_numpy(dtype=float)
            style = MODALITY_STYLES[model]
            bars = axis.bar(
                x + offset,
                values,
                width=bar_width * 0.94,
                label=model,
                linewidth=0.65 if model in {"TS", "TS+Text+Cloud"} else 0.45,
                zorder=3,
                **style,
            )
            if len(handles) < len(MODALITY_MODELS):
                handles.append(bars[0])
            axis.bar_label(
                bars,
                labels=[f"{value:.2f}" for value in values],
                padding=2,
                fontsize=6.35,
                rotation=90,
                color="#303030",
            )

        maximum = target_data["MAPE(%)"].max()
        axis.set_ylim(0, maximum * 1.19)
        axis.set_xticks(
            x,
            [f"Full test\nN={counts['Full test']}", f"Extreme subset\nN={counts['Extreme subset']}"],
            fontsize=7.5,
        )
        axis.set_title(SCENARIO_TITLES[target], fontsize=10, pad=5, fontweight="semibold")
        axis.grid(axis="y", color="#D9D9D9", linewidth=0.55, alpha=0.75, zorder=0)
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(axis="y", labelsize=7.5)
        axis.text(
            -0.16,
            1.035,
            panel_label,
            transform=axis.transAxes,
            fontsize=9.5,
            fontweight="bold",
        )
    axes[0].set_ylabel("MAPE (%)", fontsize=9)
    fig.legend(
        handles,
        MODALITY_MODELS,
        loc="upper center",
        ncol=4,
        frameon=False,
        fontsize=7.8,
        handlelength=1.6,
        columnspacing=1.1,
        bbox_to_anchor=(0.5, 0.995),
    )
    fig.text(
        0.5,
        0.015,
        "Bars show artifact-derived MAPE; lower is better. Shading marks the extreme subset.",
        ha="center",
        fontsize=7.2,
        color="#4A4A4A",
    )
    fig.subplots_adjust(left=0.075, right=0.99, top=0.85, bottom=0.22, wspace=0.31)
    _save_figure(fig, png_path, pdf_path)
    return png_path, pdf_path


def build_all_figures() -> list[Path]:
    """Regenerate both figures and their exact plotting-data artifacts."""

    baseline_data = build_baseline_plot_data()
    extreme_data = build_extreme_plot_data()
    baseline_paths = build_baseline_figure(baseline_data)
    extreme_paths = build_extreme_figure(extreme_data)
    write_checksums(ARTIFACT_DIR)
    return [*baseline_paths, *extreme_paths]


if __name__ == "__main__":
    for output in build_all_figures():
        print(output)
