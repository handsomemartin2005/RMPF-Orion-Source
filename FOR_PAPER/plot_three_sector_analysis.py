# -*- coding: utf-8 -*-
"""Deterministically render evidence-bound three-sector publication figures."""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

import numpy as np
import pandas as pd


matplotlib = None
mdates = None
plt = None


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "FOR_PAPER" / "figs" / "three_sector_analysis"
PUBLISH_DIR = PROJECT_ROOT / "figure"
CORR_PATH = (
    PROJECT_ROOT
    / "teamB"
    / "outputs"
    / "run_teamB_jiaozuo_20260228_184032"
    / "reports"
    / "corr_primary.csv"
)

RUNS = [
    {
        "key": "y_agri",
        "label": "农业",
        "title": "Agriculture",
        "path": PROJECT_ROOT / "teamC_aurora" / "outputs" / "prediction" / "y_agri" / "pred_20260311_190359",
        "color": "#59A14F",
    },
    {
        "key": "y_resident",
        "label": "居民",
        "title": "Residential",
        "path": PROJECT_ROOT / "teamC_aurora" / "outputs" / "prediction" / "y_resident" / "pred_20260307_123508",
        "color": "#4E79A7",
    },
    {
        "key": "y_proxy_industry",
        "label": "代理工商业",
        "title": "Proxy industry",
        "path": PROJECT_ROOT / "teamC_aurora" / "outputs" / "prediction" / "y_proxy_industry" / "pred_20260313_025516",
        "color": "#E15759",
    },
]

FIG_DPI = 360
FIG_SIZE = (8.2, 6.6)
TEXT = "#202020"
MUTED = "#666666"
GRID = "#E8E8E8"
OBS = "#3D3D3D"


def style_contract() -> dict[str, object]:
    return {
        "latin_font": "Times New Roman",
        "chinese_font": "Microsoft YaHei",
        "dpi": FIG_DPI,
        "observed_color": OBS,
    }


def _plot_libraries():
    """Import the optional rendering dependency only when a plot is requested."""
    global matplotlib, mdates, plt
    if plt is None:
        import matplotlib as mpl

        mpl.use("Agg")
        import matplotlib.dates as dates
        import matplotlib.pyplot as pyplot

        matplotlib = mpl
        mdates = dates
        plt = pyplot
    return matplotlib, mdates, plt


def set_style() -> None:
    mpl, _, pyplot = _plot_libraries()
    mpl.rcParams.update(
        {
            "font.family": ["Times New Roman", "Microsoft YaHei"],
            "mathtext.fontset": "stix",
            "axes.unicode_minus": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.edgecolor": "#444444",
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


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _clean_axis(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.75)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#555555")
    ax.spines["bottom"].set_color("#555555")


def _save_figure(fig: plt.Figure, stem: str) -> tuple[Path, Path]:
    _ensure_dir(OUT_DIR)
    png_path = OUT_DIR / f"{stem}.png"
    pdf_path = OUT_DIR / f"{stem}.pdf"
    fig.savefig(png_path, dpi=FIG_DPI)
    fig.savefig(pdf_path)
    plt.close(fig)
    return pdf_path, png_path


def _target_column(frame: pd.DataFrame) -> str:
    candidates = [column for column in frame.columns if column in {"target", "variable", "Unnamed: 0"}]
    if candidates:
        return candidates[0]
    return frame.columns[0]


def load_correlation_rows(top_k: int = 8) -> dict[str, pd.DataFrame]:
    """Return each target's top weather coefficients, ordered by absolute value."""
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    corr = pd.read_csv(CORR_PATH)
    target_column = _target_column(corr)
    output: dict[str, pd.DataFrame] = {}
    weather_columns = [
        column for column in corr.columns if column != target_column and not column.startswith("y_")
    ]
    for run in RUNS:
        rows = corr.loc[corr[target_column].astype(str).eq(run["key"])]
        if len(rows) != 1:
            raise ValueError(f"Expected one correlation row for {run['key']}, found {len(rows)}")
        values = pd.to_numeric(rows.iloc[0][weather_columns], errors="coerce")
        selected = (
            pd.DataFrame({"feature": values.index, "coefficient": values.to_numpy(dtype=float)})
            .replace([np.inf, -np.inf], np.nan)
            .dropna(subset=["coefficient"])
        )
        selected = selected.loc[~selected["feature"].str.startswith("y_")]
        selected["abs_coefficient"] = selected["coefficient"].abs()
        selected = selected.sort_values(["abs_coefficient", "feature"], ascending=[False, True]).head(top_k)
        if len(selected) != top_k:
            raise ValueError(f"Expected {top_k} weather fields for {run['key']}, found {len(selected)}")
        output[run["key"]] = selected.reset_index(drop=True)
    return output


def _load_fit_frame(run: dict) -> pd.DataFrame:
    frame = pd.read_csv(Path(run["path"]) / "fit_1step.csv")
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    for column in ("y_true", "y_fit_1step", "robust_weight"):
        frame[column] = pd.to_numeric(frame.get(column), errors="coerce")
    frame["is_observed"] = pd.to_numeric(frame.get("is_observed", 1), errors="coerce").fillna(1).astype(int)
    return frame.sort_values("date").reset_index(drop=True)


def _valid_fit_mask(frame: pd.DataFrame) -> pd.Series:
    return (
        frame["date"].notna()
        & np.isfinite(frame["y_true"])
        & np.isfinite(frame["y_fit_1step"])
        & frame["is_observed"].eq(1)
        & frame["robust_weight"].ge(0.6)
    )


def load_recent_fit(run: dict, n: int = 120) -> pd.DataFrame:
    """Return the final n valid frozen one-step fit rows for one target."""
    if n <= 0:
        raise ValueError("n must be positive")
    frame = _load_fit_frame(run)
    valid = frame.loc[_valid_fit_mask(frame)].copy()
    recent = valid.tail(n).reset_index(drop=True)
    if len(recent) != n:
        raise ValueError(f"{run['key']} has only {len(recent)} valid fit rows; expected {n}")
    return recent


def load_future_forecast(run: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the 21-day valid history and exactly seven frozen forecast rows."""
    history = load_recent_fit(run, n=21)
    future = pd.read_csv(Path(run["path"]) / "forecast_future.csv")
    future["date"] = pd.to_datetime(future["date"], errors="coerce")
    point_columns = [column for column in future.columns if column.startswith("pred_point")]
    if len(point_columns) != 1:
        raise ValueError(f"Expected one pred_point column for {run['key']}")
    future = future.rename(columns={point_columns[0]: "pred_point"})
    for column in ("pred_point", "pred_p10", "pred_p90"):
        future[column] = pd.to_numeric(future.get(column), errors="coerce")
    future = future.dropna(subset=["date", "pred_point", "pred_p10", "pred_p90"]).sort_values("date").reset_index(drop=True)
    if len(future) != 7:
        raise ValueError(f"Expected exactly seven forecast rows for {run['key']}, found {len(future)}")
    if not ((future["pred_p10"] <= future["pred_point"]) & (future["pred_point"] <= future["pred_p90"])).all():
        raise ValueError(f"Forecast quantile order is invalid for {run['key']}")
    return history, future


def _sector_title(index: int, run: dict) -> str:
    return f"({chr(97 + index)}) {run['title']} ({run['label']})"


def plot_weather_correlation() -> tuple[Path, Path]:
    set_style()
    _, _, pyplot = _plot_libraries()
    frames = load_correlation_rows(top_k=8)
    fig, axes = pyplot.subplots(3, 1, figsize=FIG_SIZE)
    fig.subplots_adjust(left=0.19, right=0.98, top=0.94, bottom=0.08, hspace=0.68)
    for index, (ax, run) in enumerate(zip(axes, RUNS)):
        data = frames[run["key"]].sort_values("coefficient").reset_index(drop=True)
        bars = ax.barh(data["feature"], data["coefficient"], color=run["color"], height=0.62)
        limit = max(0.12, float(data["abs_coefficient"].max()) * 1.27)
        ax.set_xlim(-limit, limit)
        ax.axvline(0, color="#555555", linewidth=0.8)
        for bar, coefficient in zip(bars, data["coefficient"]):
            offset = limit * 0.028
            ax.text(
                coefficient + (offset if coefficient >= 0 else -offset),
                bar.get_y() + bar.get_height() / 2,
                f"{coefficient:+.2f}",
                va="center",
                ha="left" if coefficient >= 0 else "right",
                fontsize=7.5,
                color=TEXT,
            )
        ax.set_title(_sector_title(index, run), loc="left", weight="bold", pad=3)
        ax.set_xlabel("Pearson correlation coefficient")
        _clean_axis(ax, grid_axis="x")
    fig.text(0.5, 0.01, "Weather correlations show association only; they do not establish causation.", ha="center", fontsize=7.5, color=MUTED)
    return _save_figure(fig, "paper_fig_sector_weather_correlation")


def plot_recent_fit() -> tuple[Path, Path]:
    set_style()
    _, _, pyplot = _plot_libraries()
    fig, axes = pyplot.subplots(3, 1, figsize=FIG_SIZE)
    fig.subplots_adjust(left=0.11, right=0.98, top=0.91, bottom=0.08, hspace=0.55)
    for index, (ax, run) in enumerate(zip(axes, RUNS)):
        data = load_recent_fit(run, n=120)
        ax.plot(data["date"], data["y_true"], color=OBS, linewidth=1.2, label="Observed")
        ax.plot(data["date"], data["y_fit_1step"], color=run["color"], linewidth=1.35, label="One-step fit")
        ax.set_title(_sector_title(index, run), loc="left", weight="bold", pad=3)
        ax.set_ylabel("Daily load")
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        _clean_axis(ax)
    axes[-1].set_xlabel("Date")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.992))
    return _save_figure(fig, "paper_fig_recent_fit_by_scenario")


def plot_future_forecast() -> tuple[Path, Path]:
    set_style()
    _, _, pyplot = _plot_libraries()
    fig, axes = pyplot.subplots(3, 1, figsize=FIG_SIZE)
    fig.subplots_adjust(left=0.11, right=0.98, top=0.89, bottom=0.08, hspace=0.55)
    for index, (ax, run) in enumerate(zip(axes, RUNS)):
        history, future = load_future_forecast(run)
        origin = future["date"].iloc[0]
        ax.plot(history["date"], history["y_true"], color=OBS, linewidth=1.2, label="Observed")
        ax.plot(history["date"], history["y_fit_1step"], color=run["color"], alpha=0.62, linewidth=1.15, label="Historical one-step fit")
        ax.fill_between(future["date"], future["pred_p10"], future["pred_p90"], color=run["color"], alpha=0.18, linewidth=0, label="P10-P90 interval")
        ax.plot(future["date"], future["pred_point"], color=run["color"], linewidth=1.55, marker="o", markersize=3.2, label="Seven-day forecast")
        ax.axvline(origin, color="#999999", linewidth=0.9, linestyle=(0, (3, 3)))
        ax.set_title(_sector_title(index, run), loc="left", weight="bold", pad=3)
        ax.set_ylabel("Daily load")
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=7))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
        _clean_axis(ax)
    axes[-1].set_xlabel("Date")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.992), columnspacing=1.4, handlelength=2.0)
    return _save_figure(fig, "paper_fig_future_forecast_by_scenario")


def write_manifest() -> Path:
    """Write source lineage and output hashes for each target/figure combination."""
    figures = {
        "paper_fig_sector_weather_correlation": (CORR_PATH, load_correlation_rows(top_k=8)),
        "paper_fig_recent_fit_by_scenario": None,
        "paper_fig_future_forecast_by_scenario": None,
    }
    rows: list[dict[str, object]] = []
    for figure, correlation_data in figures.items():
        pdf_path = OUT_DIR / f"{figure}.pdf"
        png_path = OUT_DIR / f"{figure}.png"
        if not pdf_path.exists() or not png_path.exists():
            raise FileNotFoundError(f"Cannot write manifest before output exists: {figure}")
        for run in RUNS:
            if figure == "paper_fig_sector_weather_correlation":
                data = correlation_data[1][run["key"]]
                source_path = CORR_PATH
                date_start = ""
                date_end = ""
            elif figure == "paper_fig_recent_fit_by_scenario":
                data = load_recent_fit(run, n=120)
                source_path = Path(run["path"]) / "fit_1step.csv"
                date_start = data["date"].min().date().isoformat()
                date_end = data["date"].max().date().isoformat()
            else:
                _, data = load_future_forecast(run)
                source_path = Path(run["path"]) / "forecast_future.csv"
                date_start = data["date"].min().date().isoformat()
                date_end = data["date"].max().date().isoformat()
            rows.append(
                {
                    "figure": figure,
                    "target": run["key"],
                    "source_path": str(source_path),
                    "row_count": len(data),
                    "date_start": date_start,
                    "date_end": date_end,
                    "source_sha256": _sha256(source_path),
                    "output_pdf_sha256": _sha256(pdf_path),
                    "output_png_sha256": _sha256(png_path),
                }
            )
    manifest_path = OUT_DIR / "three_sector_analysis_manifest.csv"
    pd.DataFrame(rows).to_csv(manifest_path, index=False, encoding="utf-8")
    return manifest_path


def _publish_outputs() -> None:
    _ensure_dir(PUBLISH_DIR)
    for stem in (
        "paper_fig_sector_weather_correlation",
        "paper_fig_recent_fit_by_scenario",
        "paper_fig_future_forecast_by_scenario",
    ):
        for suffix in (".pdf", ".png"):
            shutil.copy2(OUT_DIR / f"{stem}{suffix}", PUBLISH_DIR / f"{stem}{suffix}")


def main() -> None:
    plot_weather_correlation()
    plot_recent_fit()
    plot_future_forecast()
    manifest = write_manifest()
    _publish_outputs()
    print(f"Saved figures and manifest to: {OUT_DIR}")
    print(f"Manifest: {manifest}")


if __name__ == "__main__":
    main()
