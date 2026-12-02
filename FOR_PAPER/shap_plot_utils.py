# -*- coding: utf-8 -*-
"""Shared plotting utilities for paper-ready SHAP figures."""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap


FIG_DPI = 320
TEXT_COLOR = "#1f2933"
MUTED_COLOR = "#667085"
GRID_COLOR = "#d7dee8"
BLUE = "#2f80ed"
TEAL = "#00a6a6"
AMBER = "#f2a541"
MAGENTA = "#d45087"
GREEN = "#4caf50"
NEGATIVE_BLUE = "#1884e8"
POSITIVE_RED = "#f04b78"

GROUP_COLORS = {
    "time": "#2f80ed",
    "vision": "#00a6a6",
    "text": "#f2a541",
}

SHAP_CMAP = LinearSegmentedColormap.from_list(
    "paper_shap_blue_magenta",
    ["#1685e8", "#704bd1", "#ff0a57"],
)


def set_publication_style() -> None:
    """Use a compact, readable style that works for Chinese and English labels."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Microsoft YaHei",
                "SimHei",
                "Noto Sans CJK SC",
                "Arial Unicode MS",
                "DejaVu Sans",
            ],
            "axes.unicode_minus": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.edgecolor": "#20262e",
            "axes.labelcolor": TEXT_COLOR,
            "xtick.color": TEXT_COLOR,
            "ytick.color": TEXT_COLOR,
            "text.color": TEXT_COLOR,
            "axes.titleweight": "bold",
            "axes.titlesize": 14,
            "axes.labelsize": 11,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.5,
            "figure.titlesize": 14,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def save_figure(fig: plt.Figure, out_path: Path, close: bool = True) -> None:
    """Save both PNG and PDF versions with the same stem."""
    out_path = Path(out_path)
    ensure_dir(out_path.parent)
    if out_path.suffix:
        png_path = out_path.with_suffix(".png")
        pdf_path = out_path.with_suffix(".pdf")
    else:
        png_path = out_path.with_suffix(".png")
        pdf_path = out_path.with_suffix(".pdf")

    fig.savefig(png_path, dpi=FIG_DPI, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    if close:
        plt.close(fig)


def safe_stem(text: str) -> str:
    text = re.sub(r"[\\/:*?\"<>|]+", "_", str(text))
    text = re.sub(r"\s+", "_", text.strip())
    return text[:120]


def pretty_feature_name(name: str) -> str:
    """Make generated feature names readable while keeping their meaning."""
    s = str(name)

    lag_match = re.fullmatch(r"y_agri_lag(\d+)", s)
    if lag_match:
        return f"Agri lag {lag_match.group(1)}d"

    roll_mean_match = re.fullmatch(r"y_agri_roll_mean_(\d+)", s)
    if roll_mean_match:
        return f"Agri rolling mean {roll_mean_match.group(1)}d"

    roll_std_match = re.fullmatch(r"y_agri_roll_std_(\d+)", s)
    if roll_std_match:
        return f"Agri rolling std {roll_std_match.group(1)}d"

    diff_match = re.fullmatch(r"y_agri_diff_(\d+)", s)
    if diff_match:
        return f"Agri diff {diff_match.group(1)}d"

    embed_match = re.fullmatch(r"(time|vision|text)_(\d+)", s)
    if embed_match:
        return f"{embed_match.group(1).title()} emb {int(embed_match.group(2)):03d}"

    replacements = {
        "dayofweek": "Day of week",
        "dayofyear": "Day of year",
        "weekofyear": "Week of year",
        "is_weekend": "Weekend",
        "dow_sin": "Weekday sin",
        "dow_cos": "Weekday cos",
        "doy_sin": "Day-of-year sin",
        "doy_cos": "Day-of-year cos",
        "month_sin": "Month sin",
        "month_cos": "Month cos",
    }
    if s in replacements:
        return replacements[s]

    return s.replace("_", " ")


def pretty_feature_names(names: list[str] | pd.Index) -> list[str]:
    return [pretty_feature_name(name) for name in names]


def plot_frame_for_shap(X_df: pd.DataFrame) -> pd.DataFrame:
    X_plot = X_df.copy()
    X_plot.columns = pretty_feature_names(X_plot.columns)
    return X_plot


def _clean_axis(ax: plt.Axes, grid_axis: str = "x") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#98a2b3")
    ax.spines["bottom"].set_color("#98a2b3")
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID_COLOR, linewidth=0.8, alpha=0.85)
        ax.set_axisbelow(True)


def _fmt_num(value: float) -> str:
    value = float(value)
    if abs(value) >= 100:
        return f"{value:.1f}"
    if abs(value) >= 10:
        return f"{value:.2f}"
    if abs(value) >= 1:
        return f"{value:.3f}"
    return f"{value:.4f}"


def plot_importance_bar(
    imp_df: pd.DataFrame,
    out_path: Path,
    title: str,
    topk: int = 20,
    value_col: str = "mean_abs_shap",
    group_col: str | None = None,
    xlabel: str = "mean(|SHAP value|)",
    log_scale: bool = False,
) -> None:
    set_publication_style()
    plot_df = imp_df.head(topk).copy()
    plot_df["label"] = pretty_feature_names(plot_df["feature"])
    total = float(imp_df[value_col].sum())
    plot_df["share"] = np.where(total > 0, plot_df[value_col] / total * 100.0, 0.0)
    plot_df = plot_df.iloc[::-1].reset_index(drop=True)

    height = max(4.8, 0.42 * len(plot_df) + 1.2)
    fig, ax = plt.subplots(figsize=(9.2, height))

    if group_col and group_col in plot_df.columns:
        colors = [GROUP_COLORS.get(str(g), BLUE) for g in plot_df[group_col]]
    else:
        colors = [BLUE] * len(plot_df)

    bars = ax.barh(plot_df["label"], plot_df[value_col], color=colors, height=0.68)
    max_value = max(float(plot_df[value_col].max()), 1e-12)
    label_offset = max_value * 0.012

    for bar, value, share in zip(bars, plot_df[value_col], plot_df["share"]):
        ax.text(
            bar.get_width() + label_offset,
            bar.get_y() + bar.get_height() / 2,
            f"{_fmt_num(value)}  ({share:.1f}%)",
            va="center",
            ha="left",
            fontsize=8.8,
            color=MUTED_COLOR,
        )

    ax.set_title(title, loc="left", pad=12)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("")
    ax.set_xlim(0, max_value * 1.23)

    if log_scale and max_value > 0:
        ax.set_xscale("symlog", linthresh=max_value * 0.002)
        ax.set_xlabel(f"{xlabel} (symlog scale)")

    _clean_axis(ax, grid_axis="x")
    fig.tight_layout()
    save_figure(fig, out_path)


def plot_group_importance_bar(
    group_df: pd.DataFrame,
    out_path: Path,
    title: str,
    value_col: str = "mean_abs_shap_sum",
) -> None:
    set_publication_style()
    plot_df = group_df.copy()
    total = float(plot_df[value_col].sum())
    plot_df["share"] = np.where(total > 0, plot_df[value_col] / total * 100.0, 0.0)

    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    colors = [GROUP_COLORS.get(str(g), BLUE) for g in plot_df["group"]]
    bars = ax.bar(plot_df["group"], plot_df[value_col], color=colors, width=0.58)
    max_value = max(float(plot_df[value_col].max()), 1e-12)

    for bar, value, share in zip(bars, plot_df[value_col], plot_df["share"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + max_value * 0.025,
            f"{_fmt_num(value)}\n{share:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9,
            color=TEXT_COLOR,
        )

    ax.set_title(title, loc="left", pad=12)
    ax.set_xlabel("Modality")
    ax.set_ylabel("sum(mean(|SHAP value|))")
    ax.set_ylim(0, max_value * 1.18)
    _clean_axis(ax, grid_axis="y")
    fig.tight_layout()
    save_figure(fig, out_path)


def plot_group_donut(
    group_df: pd.DataFrame,
    out_path: Path,
    title: str,
    value_col: str = "mean_abs_shap_sum",
) -> None:
    set_publication_style()
    plot_df = group_df.copy()
    colors = [GROUP_COLORS.get(str(g), BLUE) for g in plot_df["group"]]
    values = plot_df[value_col].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(5.8, 5.2))
    wedges, texts, autotexts = ax.pie(
        values,
        labels=plot_df["group"],
        colors=colors,
        startangle=90,
        counterclock=False,
        autopct=lambda pct: f"{pct:.1f}%",
        pctdistance=0.78,
        wedgeprops={"width": 0.38, "edgecolor": "white", "linewidth": 2},
        textprops={"fontsize": 10, "color": TEXT_COLOR},
    )
    for text in autotexts:
        text.set_fontsize(9.5)
        text.set_color("white")
        text.set_weight("bold")

    ax.set_title(title, loc="left", pad=12)
    ax.set_aspect("equal")
    fig.tight_layout()
    save_figure(fig, out_path)


def plot_shap_beeswarm(
    shap_values: np.ndarray,
    X_df: pd.DataFrame,
    out_path: Path,
    title: str,
    max_display: int = 20,
) -> None:
    import shap

    set_publication_style()
    X_plot = plot_frame_for_shap(X_df)
    height = max(5.2, 0.34 * min(max_display, X_plot.shape[1]) + 2.0)
    shap.summary_plot(
        shap_values,
        X_plot,
        show=False,
        max_display=max_display,
        plot_size=(9.2, height),
        color=SHAP_CMAP,
        color_bar_label="Feature value",
    )
    fig = plt.gcf()
    main_ax = fig.axes[0]
    main_ax.set_title(title, loc="left", pad=12, fontsize=14, fontweight="bold")
    main_ax.set_xlabel("SHAP value (impact on model output)")
    for ax in fig.axes:
        ax.tick_params(labelsize=9.5)
        ax.xaxis.label.set_size(10.5)
        ax.yaxis.label.set_size(10.5)
    fig.tight_layout()
    save_figure(fig, out_path)


def plot_shap_waterfall(
    shap_values_row: np.ndarray,
    base_value: float,
    data_row: pd.Series,
    out_path: Path,
    title: str,
    max_display: int = 16,
) -> None:
    import shap

    set_publication_style()
    explanation = shap.Explanation(
        values=np.asarray(shap_values_row, dtype=float),
        base_values=float(base_value),
        data=data_row.to_numpy(dtype=float),
        feature_names=pretty_feature_names(data_row.index),
    )
    fig = plt.figure(figsize=(9.4, 6.0))
    shap.plots.waterfall(explanation, max_display=max_display, show=False)
    fig = plt.gcf()
    fig.suptitle(title, x=0.02, y=1.01, ha="left", fontsize=14, fontweight="bold")
    for ax in fig.axes:
        ax.tick_params(labelsize=9.5)
    fig.tight_layout()
    save_figure(fig, out_path)


def _binned_mean_line(x: np.ndarray, y: np.ndarray, n_bins: int = 12) -> tuple[np.ndarray, np.ndarray]:
    if len(x) < 4 or np.nanmin(x) == np.nanmax(x):
        return np.array([]), np.array([])

    quantiles = np.linspace(0, 1, n_bins + 1)
    edges = np.unique(np.nanquantile(x, quantiles))
    if len(edges) <= 2:
        return np.array([]), np.array([])

    centers = []
    means = []
    for left, right in zip(edges[:-1], edges[1:]):
        if right == edges[-1]:
            mask = (x >= left) & (x <= right)
        else:
            mask = (x >= left) & (x < right)
        if mask.sum() == 0:
            continue
        centers.append(float(np.nanmedian(x[mask])))
        means.append(float(np.nanmean(y[mask])))
    return np.asarray(centers), np.asarray(means)


def plot_dependence(
    feature: str,
    shap_values: np.ndarray,
    X_df: pd.DataFrame,
    feature_names: list[str],
    out_path: Path,
    title_prefix: str = "SHAP dependence",
) -> None:
    set_publication_style()
    idx = feature_names.index(feature)
    x = X_df[feature].to_numpy(dtype=float)
    y = np.asarray(shap_values[:, idx], dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]

    fig, ax = plt.subplots(figsize=(6.8, 4.7))
    sc = ax.scatter(
        x,
        y,
        c=x,
        cmap=SHAP_CMAP,
        s=18,
        alpha=0.78,
        linewidth=0,
    )
    line_x, line_y = _binned_mean_line(x, y)
    if len(line_x) > 0:
        ax.plot(line_x, line_y, color="#20262e", linewidth=2.0, label="Binned mean")
        ax.legend(frameon=False, loc="best")

    ax.axhline(0, color="#7a8796", linewidth=1.0, linestyle="--", alpha=0.8)
    ax.axvline(float(np.nanmedian(x)), color="#a6b0bd", linewidth=0.9, linestyle=":", alpha=0.9)
    ax.set_title(f"{title_prefix}: {pretty_feature_name(feature)}", loc="left", pad=12)
    ax.set_xlabel(pretty_feature_name(feature))
    ax.set_ylabel("SHAP value")
    cbar = fig.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label("Feature value")
    cbar.ax.tick_params(labelsize=8.5)
    _clean_axis(ax, grid_axis="both")
    fig.tight_layout()
    save_figure(fig, out_path)


def plot_dependence_grid(
    features: list[str],
    shap_values: np.ndarray,
    X_df: pd.DataFrame,
    feature_names: list[str],
    out_path: Path,
    title: str,
    ncols: int = 2,
) -> None:
    set_publication_style()
    features = features[:]
    nrows = max(1, math.ceil(len(features) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(9.6, 3.7 * nrows), squeeze=False)

    for ax, feature in zip(axes.ravel(), features):
        idx = feature_names.index(feature)
        x = X_df[feature].to_numpy(dtype=float)
        y = np.asarray(shap_values[:, idx], dtype=float)
        mask = np.isfinite(x) & np.isfinite(y)
        x = x[mask]
        y = y[mask]
        ax.scatter(x, y, c=x, cmap=SHAP_CMAP, s=12, alpha=0.72, linewidth=0)
        line_x, line_y = _binned_mean_line(x, y)
        if len(line_x) > 0:
            ax.plot(line_x, line_y, color="#20262e", linewidth=1.8)
        ax.axhline(0, color="#7a8796", linewidth=0.9, linestyle="--", alpha=0.8)
        if len(x) > 0:
            ax.axvline(float(np.nanmedian(x)), color="#a6b0bd", linewidth=0.8, linestyle=":", alpha=0.9)
        ax.set_title(pretty_feature_name(feature), loc="left", fontsize=11.5)
        ax.set_xlabel("Feature value")
        ax.set_ylabel("SHAP value")
        _clean_axis(ax, grid_axis="both")

    for ax in axes.ravel()[len(features):]:
        ax.axis("off")

    fig.suptitle(title, x=0.02, ha="left", fontweight="bold")
    fig.tight_layout()
    save_figure(fig, out_path)


def plot_shap_heatmap_by_date(
    shap_by_date_df: pd.DataFrame,
    out_path: Path,
    title: str,
    date_col: str = "date",
) -> None:
    set_publication_style()
    df = shap_by_date_df.copy()
    if date_col not in df.columns:
        raise ValueError(f"{date_col} column is required for SHAP heatmap")

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    feature_cols = [c for c in df.columns if c != date_col]
    values = df[feature_cols].to_numpy(dtype=float).T
    if values.size == 0:
        return

    vmax = float(np.nanpercentile(np.abs(values), 98))
    vmax = vmax if np.isfinite(vmax) and vmax > 0 else 1.0

    height = max(4.6, 0.38 * len(feature_cols) + 1.2)
    fig, ax = plt.subplots(figsize=(10.0, height))
    im = ax.imshow(values, aspect="auto", cmap="coolwarm", vmin=-vmax, vmax=vmax)
    ax.set_title(title, loc="left", pad=12)
    ax.set_yticks(np.arange(len(feature_cols)))
    ax.set_yticklabels(pretty_feature_names(feature_cols))
    tick_count = min(7, len(df))
    tick_idx = np.linspace(0, len(df) - 1, tick_count, dtype=int)
    ax.set_xticks(tick_idx)
    ax.set_xticklabels(
        [df.iloc[i][date_col].strftime("%Y-%m-%d") for i in tick_idx],
        rotation=35,
        ha="right",
    )
    ax.set_xlabel("Date")
    ax.set_ylabel("")
    for spine in ax.spines.values():
        spine.set_visible(False)
    cbar = fig.colorbar(im, ax=ax, pad=0.015)
    cbar.set_label("SHAP value")
    cbar.ax.tick_params(labelsize=8.5)
    fig.tight_layout()
    save_figure(fig, out_path)


def plot_surrogate_fit(
    pred_df: pd.DataFrame,
    out_path: Path,
    title: str,
    date_col: str = "date",
    truth_col: str = "aurora_output",
    pred_col: str = "surrogate_pred",
) -> None:
    set_publication_style()
    df = pred_df.copy()
    if date_col in df.columns:
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        x = df[date_col]
        xlabel = "Date"
    else:
        x = np.arange(len(df))
        xlabel = "Sample index"

    residual = df[truth_col].to_numpy(dtype=float) - df[pred_col].to_numpy(dtype=float)
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(9.5, 6.2),
        gridspec_kw={"height_ratios": [2.2, 1.0], "hspace": 0.18},
        sharex=True,
    )
    ax = axes[0]
    ax.plot(x, df[truth_col], color=TEXT_COLOR, linewidth=1.5, label="Aurora output")
    ax.plot(x, df[pred_col], color=BLUE, linewidth=1.25, alpha=0.9, label="Surrogate")
    ax.set_title(title, loc="left", pad=12)
    ax.set_ylabel("Model output")
    ax.legend(frameon=False, ncols=2, loc="best")
    _clean_axis(ax, grid_axis="y")

    ax_res = axes[1]
    ax_res.fill_between(x, residual, 0, color=AMBER, alpha=0.45, linewidth=0)
    ax_res.plot(x, residual, color=AMBER, linewidth=1.0)
    ax_res.axhline(0, color="#7a8796", linewidth=1.0, linestyle="--", alpha=0.8)
    ax_res.set_ylabel("Residual")
    ax_res.set_xlabel(xlabel)
    _clean_axis(ax_res, grid_axis="y")
    fig.autofmt_xdate(rotation=35, ha="right")
    fig.tight_layout()
    save_figure(fig, out_path)
