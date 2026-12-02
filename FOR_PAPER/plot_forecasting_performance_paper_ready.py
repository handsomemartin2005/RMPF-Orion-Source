# -*- coding: utf-8 -*-
"""Draw paper-ready forecasting performance figures for three load scenarios."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "FOR_PAPER" / "figs" / "forecasting_performance"

RUNS = [
    {
        "key": "y_agri",
        "label": "农业",
        "title": "农业负荷",
        "path": PROJECT_ROOT
        / "teamC_aurora"
        / "outputs"
        / "prediction"
        / "y_agri"
        / "pred_20260311_190359",
        "color": "#59A14F",
    },
    {
        "key": "y_resident",
        "label": "居民",
        "title": "居民负荷",
        "path": PROJECT_ROOT
        / "teamC_aurora"
        / "outputs"
        / "prediction"
        / "y_resident"
        / "pred_20260307_123508",
        "color": "#4E79A7",
    },
    {
        "key": "y_proxy_industry",
        "label": "代理工商业",
        "title": "代理工商业负荷",
        "path": PROJECT_ROOT
        / "teamC_aurora"
        / "outputs"
        / "prediction"
        / "y_proxy_industry"
        / "pred_20260313_025516",
        "color": "#E15759",
    },
]

FIG_DPI = 360
TEXT = "#202020"
MUTED = "#666666"
GRID = "#E8E8E8"
OBS = "#3D3D3D"
BAND = "#D8E4F2"


def set_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Microsoft YaHei", "SimHei", "SimSun", "STSong", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.edgecolor": "#333333",
            "axes.labelcolor": TEXT,
            "xtick.color": TEXT,
            "ytick.color": TEXT,
            "text.color": TEXT,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def save_fig(fig: plt.Figure, stem: str) -> None:
    ensure_dir(OUT_DIR)
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=FIG_DPI, bbox_inches="tight")
    fig.savefig(OUT_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def clean_axis(ax: plt.Axes) -> None:
    ax.grid(True, axis="y", color=GRID, linewidth=0.8, alpha=0.9)
    ax.set_axisbelow(True)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#555555")
    ax.spines["bottom"].set_color("#555555")


def load_run(run: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    run_dir = Path(run["path"])
    fit = pd.read_csv(run_dir / "fit_1step.csv")
    fut = pd.read_csv(run_dir / "forecast_future.csv")
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))

    fit["date"] = pd.to_datetime(fit["date"])
    fut["date"] = pd.to_datetime(fut["date"])
    fit["y_true"] = pd.to_numeric(fit["y_true"], errors="coerce")
    fit["y_fit_1step"] = pd.to_numeric(fit["y_fit_1step"], errors="coerce")
    fit["robust_weight"] = pd.to_numeric(fit.get("robust_weight", 1.0), errors="coerce").fillna(1.0)
    fit["is_observed"] = pd.to_numeric(fit.get("is_observed", 1), errors="coerce").fillna(1).astype(int)

    pred_col = next(c for c in fut.columns if c.startswith("pred_point"))
    fut = fut.rename(columns={pred_col: "pred_point"})
    for col in ["pred_point", "pred_p10", "pred_p90"]:
        fut[col] = pd.to_numeric(fut[col], errors="coerce")
    return fit, fut, metrics


def eval_mask(df: pd.DataFrame, weight_min: float = 0.6) -> pd.Series:
    return (
        df["date"].notna()
        & df["y_true"].notna()
        & df["y_fit_1step"].notna()
        & (df["is_observed"] == 1)
        & (df["robust_weight"] >= weight_min)
    )


def metric_text(metrics: dict) -> str:
    return (
        f"MAE={metrics['MAE']:.2f}   "
        f"RMSE={metrics['RMSE']:.2f}   "
        f"MAPE={metrics['MAPE(%)']:.2f}%"
    )


def plot_fit_overview() -> None:
    fig, axes = plt.subplots(
        nrows=3,
        ncols=1,
        figsize=(8.2, 6.8),
        sharex=False,
    )
    fig.subplots_adjust(top=0.91, hspace=0.42)

    for ax, run in zip(axes, RUNS):
        fit, _, metrics = load_run(run)
        mask = eval_mask(fit)
        d = fit.loc[mask].sort_values("date").tail(365).copy()

        ax.plot(d["date"], d["y_true"], color=OBS, linewidth=1.25, alpha=0.88, label="真实值")
        ax.plot(d["date"], d["y_fit_1step"], color=run["color"], linewidth=1.55, label="一步预测")

        ax.set_title(run["title"], loc="left", fontsize=10, weight="bold", pad=4)
        ax.set_ylabel("日电量", fontsize=9)
        ax.text(
            0.012,
            0.88,
            metric_text(metrics),
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8.4,
            color=MUTED,
        )
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        clean_axis(ax)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.005),
        ncol=2,
        frameon=False,
        handlelength=2.4,
        columnspacing=2.6,
    )
    axes[-1].set_xlabel("日期")
    for ax in axes:
        for label in ax.get_xticklabels():
            label.set_rotation(0)
            label.set_horizontalalignment("center")
    save_fig(fig, "paper_fig_overall_fit_by_scenario")


def plot_future_forecast() -> None:
    fig, axes = plt.subplots(
        nrows=3,
        ncols=1,
        figsize=(8.2, 6.4),
        sharex=False,
    )
    fig.subplots_adjust(top=0.90, hspace=0.42)

    for ax, run in zip(axes, RUNS):
        fit, fut, metrics = load_run(run)
        mask = eval_mask(fit)
        hist = fit.loc[mask].sort_values("date").tail(21).copy()
        forecast_start = fut["date"].min()

        ax.plot(hist["date"], hist["y_true"], color=OBS, linewidth=1.35, alpha=0.88, label="真实值")
        ax.plot(hist["date"], hist["y_fit_1step"], color=run["color"], linewidth=1.35, alpha=0.55, label="历史一步预测")
        ax.plot(
            fut["date"],
            fut["pred_point"],
            color=run["color"],
            linewidth=1.75,
            marker="o",
            markersize=3.2,
            label="未来7天预测",
        )
        ax.fill_between(
            fut["date"],
            fut["pred_p10"],
            fut["pred_p90"],
            color=run["color"],
            alpha=0.18,
            linewidth=0,
            label="P10--P90区间",
        )
        ax.axvline(forecast_start, color="#999999", linewidth=0.9, linestyle=(0, (3, 3)))
        ax.text(
            forecast_start,
            0.93,
            "预测起点",
            transform=ax.get_xaxis_transform(),
            ha="left",
            va="top",
            fontsize=8,
            color=MUTED,
        )

        ax.set_title(run["title"], loc="left", fontsize=10, weight="bold", pad=4)
        ax.set_ylabel("日电量", fontsize=9)
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=7))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
        clean_axis(ax)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.005),
        ncol=4,
        frameon=False,
        handlelength=2.2,
        columnspacing=1.8,
    )
    axes[-1].set_xlabel("日期（2025年）")
    save_fig(fig, "paper_fig_future_forecast_by_scenario")


def write_summary() -> None:
    ensure_dir(OUT_DIR)
    rows = []
    for run in RUNS:
        _, _, metrics = load_run(run)
        rows.append(
            {
                "scenario": run["label"],
                "target": run["key"],
                "run_dir": str(run["path"]),
                "MAE": metrics["MAE"],
                "RMSE": metrics["RMSE"],
                "MAPE(%)": metrics["MAPE(%)"],
                "eval_points": metrics.get("eval_points"),
            }
        )
    pd.DataFrame(rows).to_csv(OUT_DIR / "forecasting_performance_summary.csv", index=False, encoding="utf-8-sig")


def main() -> None:
    set_style()
    plot_fit_overview()
    plot_future_forecast()
    write_summary()
    print(f"Saved forecasting performance figures to: {OUT_DIR}")


if __name__ == "__main__":
    main()
