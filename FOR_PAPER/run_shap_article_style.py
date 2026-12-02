# -*- coding: utf-8 -*-
"""Create article-style SHAP composite figures from generated SHAP outputs.

Run `python FOR_PAPER/run_shap_agri.py` first so the SHAP arrays and feature
matrix exist under `FOR_PAPER/figs/SHAP`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle, FancyArrowPatch

from shap_plot_utils import pretty_feature_name, pretty_feature_names, safe_stem


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SHAP_DIR = PROJECT_ROOT / "FOR_PAPER" / "figs" / "SHAP"
OUT_DIR = PROJECT_ROOT / "FOR_PAPER" / "figs" / "SHAP_ARTICLE_STYLE"

FIG_DPI = 320
RED = "#a33a3a"
TEAL = "#4fa79b"
LIGHT_BLUE = "#dfe9f7"
GRID = "#e8e8e8"
TEXT = "#202020"
MUTED = "#666666"
HEADER = "#d9d9d9"

ARTICLE_CMAP = LinearSegmentedColormap.from_list(
    "article_teal_red",
    [TEAL, "#f8f8f8", RED],
)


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
            "axes.titlesize": 11,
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


def save_article_fig(fig: plt.Figure, out_path: Path) -> None:
    ensure_dir(out_path.parent)
    fig.savefig(out_path.with_suffix(".png"), dpi=FIG_DPI, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def add_article_frame(fig: plt.Figure, title: str) -> None:
    """Add the grey title strip and dashed border used in the reference style."""
    frame = Rectangle(
        (0.006, 0.006),
        0.988,
        0.988,
        transform=fig.transFigure,
        fill=False,
        linewidth=1.2,
        linestyle=(0, (3, 3)),
        edgecolor="black",
        zorder=1000,
    )
    header = Rectangle(
        (0.006, 0.958),
        0.988,
        0.036,
        transform=fig.transFigure,
        facecolor=HEADER,
        edgecolor="none",
        zorder=999,
    )
    fig.patches.extend([header, frame])
    fig.text(
        0.5,
        0.976,
        title,
        ha="center",
        va="center",
        fontsize=13,
        weight="bold",
        zorder=1001,
    )


def clean_axis(ax: plt.Axes) -> None:
    ax.grid(True, color=GRID, linewidth=0.7, alpha=0.85)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)
        spine.set_color("#555555")


def regression_stats(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if mask.sum() == 0:
        return np.nan, np.nan, np.nan
    err = y_true[mask] - y_pred[mask]
    rmse = float(np.sqrt(np.mean(err**2)))
    mae = float(np.mean(np.abs(err)))
    denom = float(np.sum((y_true[mask] - np.mean(y_true[mask])) ** 2))
    r2 = np.nan if denom <= 0 else float(1 - np.sum(err**2) / denom)
    return r2, rmse, mae


def load_generated_outputs() -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, pd.DataFrame, dict]:
    required = [
        SHAP_DIR / "shap_values.npy",
        SHAP_DIR / "shap_feature_matrix_used.csv",
        SHAP_DIR / "shap_feature_importance.csv",
        SHAP_DIR / "surrogate_fit_vs_aurora.csv",
        SHAP_DIR / "surrogate_metrics.json",
    ]
    missing = [p for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "请先运行 python FOR_PAPER/run_shap_agri.py，缺少文件："
            + ", ".join(str(p) for p in missing)
        )

    X_df = pd.read_csv(SHAP_DIR / "shap_feature_matrix_used.csv")
    shap_values = np.load(SHAP_DIR / "shap_values.npy")
    imp_df = pd.read_csv(SHAP_DIR / "shap_feature_importance.csv")
    pred_df = pd.read_csv(SHAP_DIR / "surrogate_fit_vs_aurora.csv")
    with open(SHAP_DIR / "surrogate_metrics.json", "r", encoding="utf-8") as f:
        metrics = json.load(f)

    return X_df, shap_values, imp_df, pred_df, metrics


def stable_jitter(n: int, scale: float = 0.27, seed: int = 2026) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(0, scale, size=n)


def normalized_feature_values(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    lo, hi = np.nanpercentile(values, [2, 98])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return np.full_like(values, 0.5, dtype=float)
    out = (values - lo) / (hi - lo)
    return np.clip(out, 0, 1)


def lowess_curve(x: np.ndarray, y: np.ndarray, frac: float = 0.22, n_points: int = 140) -> tuple[np.ndarray, np.ndarray]:
    """Small dependency-free LOWESS smoother."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if len(x) < 10 or np.nanmin(x) == np.nanmax(x):
        return np.array([]), np.array([])

    order = np.argsort(x)
    x = x[order]
    y = y[order]
    grid = np.linspace(float(x.min()), float(x.max()), n_points)
    span = max(8, int(math.ceil(frac * len(x))))
    smoothed = []

    for gx in grid:
        dist = np.abs(x - gx)
        h = np.partition(dist, min(span, len(dist) - 1))[min(span, len(dist) - 1)]
        if h <= 0:
            h = dist.max() if dist.max() > 0 else 1.0
        w = (1 - np.clip(dist / h, 0, 1) ** 3) ** 3
        X = np.column_stack([np.ones_like(x), x - gx])
        WX = X * w[:, None]
        beta, *_ = np.linalg.lstsq(WX.T @ X, WX.T @ y, rcond=None)
        smoothed.append(beta[0])

    return grid, np.asarray(smoothed)


def zero_crossing(x: np.ndarray, y: np.ndarray) -> float | None:
    if len(x) < 2:
        return None
    signs = np.sign(y)
    idx = np.where(np.diff(signs) != 0)[0]
    if len(idx) == 0:
        return None
    i = idx[0]
    x0, x1 = x[i], x[i + 1]
    y0, y1 = y[i], y[i + 1]
    if y1 == y0:
        return float(x0)
    return float(x0 - y0 * (x1 - x0) / (y1 - y0))


def plot_model_validation(pred_df: pd.DataFrame, metrics: dict) -> None:
    set_style()
    df = pred_df.copy()
    y_true = df["aurora_output"].to_numpy(dtype=float)
    y_pred = df["surrogate_pred"].to_numpy(dtype=float)
    residual = y_true - y_pred
    train_size = int(metrics.get("train_size", int(len(df) * 0.8)))
    split = np.array(["Train data"] * len(df), dtype=object)
    split[train_size:] = "Test data"

    fig = plt.figure(figsize=(7.5, 6.7))
    gs = gridspec.GridSpec(
        3,
        3,
        figure=fig,
        height_ratios=[0.8, 4.0, 1.45],
        width_ratios=[4.2, 0.15, 1.05],
        hspace=0.08,
        wspace=0.05,
        left=0.09,
        right=0.94,
        bottom=0.08,
        top=0.91,
    )
    ax_histx = fig.add_subplot(gs[0, 0])
    ax_main = fig.add_subplot(gs[1, 0])
    ax_histy = fig.add_subplot(gs[1, 2], sharey=ax_main)
    ax_res = fig.add_subplot(gs[2, 0], sharex=ax_main)

    train_mask = split == "Train data"
    colors = np.where(train_mask, "#8a8a8a", RED)
    ax_main.scatter(y_true, y_pred, c=colors, s=11, alpha=0.58, linewidths=0)
    lim_lo = float(min(np.nanmin(y_true), np.nanmin(y_pred)))
    lim_hi = float(max(np.nanmax(y_true), np.nanmax(y_pred)))
    pad = (lim_hi - lim_lo) * 0.08
    lim_lo -= pad
    lim_hi += pad
    fit = np.polyfit(y_true, y_pred, 1)
    xx = np.linspace(lim_lo, lim_hi, 120)
    ax_main.plot(xx, xx, color="black", linestyle="--", linewidth=1.0)
    ax_main.plot(xx, fit[0] * xx + fit[1], color="black", linewidth=1.2, label="Fitted line")
    ax_main.set_xlim(lim_lo, lim_hi)
    ax_main.set_ylim(lim_lo, lim_hi)
    ax_main.set_xlabel("Aurora output")
    ax_main.set_ylabel("Surrogate prediction")
    ax_main.set_title("Random Forest surrogate", fontsize=12, weight="bold")
    clean_axis(ax_main)

    train_r2, train_rmse, train_mae = regression_stats(y_true[train_mask], y_pred[train_mask])
    test_r2, test_rmse, test_mae = regression_stats(y_true[~train_mask], y_pred[~train_mask])
    text = (
        f"Train R2 = {train_r2:.3f}, RMSE = {train_rmse:.2f}\n"
        f"Test R2 = {test_r2:.3f}, RMSE = {test_rmse:.2f}"
    )
    ax_main.text(0.04, 0.92, text, transform=ax_main.transAxes, ha="left", va="top", color=RED)
    ax_main.scatter([], [], c="#8a8a8a", s=16, label="Train data")
    ax_main.scatter([], [], c=RED, s=16, label="Test data")
    ax_main.legend(frameon=False, loc="lower right")

    ax_histx.hist(y_true[train_mask], bins=32, color="#b9b9b9", alpha=0.65, density=True)
    ax_histx.hist(y_true[~train_mask], bins=32, color=RED, alpha=0.45, density=True)
    ax_histx.axis("off")

    ax_histy.hist(y_pred[train_mask], bins=32, orientation="horizontal", color="#b9b9b9", alpha=0.65, density=True)
    ax_histy.hist(y_pred[~train_mask], bins=32, orientation="horizontal", color=RED, alpha=0.45, density=True)
    ax_histy.axis("off")

    ax_res.scatter(y_true, residual, c=colors, s=10, alpha=0.55, linewidths=0)
    ax_res.axhline(0, color="black", linewidth=1.0)
    ax_res.set_xlabel("Aurora output")
    ax_res.set_ylabel("Residual")
    clean_axis(ax_res)
    ax_res.text(
        0.98,
        0.88,
        f"MAE (Train) = {train_mae:.3f}\nMAE (Test) = {test_mae:.3f}",
        transform=ax_res.transAxes,
        ha="right",
        va="top",
        color=TEXT,
    )

    add_article_frame(fig, "图 1：模型性能验证图")
    save_article_fig(fig, OUT_DIR / "fig1_model_validation")


def plot_global_contribution(X_df: pd.DataFrame, shap_values: np.ndarray, imp_df: pd.DataFrame, topk: int = 18) -> None:
    set_style()
    features = imp_df["feature"].head(topk).tolist()
    feature_indices = [X_df.columns.get_loc(f) for f in features]
    plot_imp = imp_df.set_index("feature").loc[features].copy()
    total = float(imp_df["mean_abs_shap"].sum())
    shares = plot_imp["mean_abs_shap"].to_numpy(dtype=float) / total * 100.0

    fig, ax = plt.subplots(figsize=(8.8, 7.0))
    fig.subplots_adjust(left=0.22, right=0.88, bottom=0.09, top=0.88)
    ax_bar = ax.twiny()
    ax_bar.set_zorder(0)
    ax.set_zorder(2)
    ax.patch.set_alpha(0)
    ypos = np.arange(len(features))[::-1]

    ax_bar.barh(
        ypos,
        plot_imp["mean_abs_shap"],
        height=0.72,
        color=LIGHT_BLUE,
        alpha=0.55,
        edgecolor="none",
        zorder=0,
    )
    ax_bar.set_xlabel("Mean Absolute SHAP Value")
    ax_bar.xaxis.set_label_position("top")
    ax_bar.xaxis.tick_top()
    ax_bar.set_ylim(-0.7, len(features) - 0.3)
    ax_bar.set_xlim(0, float(plot_imp["mean_abs_shap"].max()) * 1.12)
    for y, value, share in zip(ypos, plot_imp["mean_abs_shap"], shares):
        ax_bar.text(value + plot_imp["mean_abs_shap"].max() * 0.01, y, f"{share:.1f}%", va="center", fontsize=8)

    all_color_values = []
    for idx in feature_indices:
        all_color_values.extend(normalized_feature_values(X_df.iloc[:, idx].to_numpy(dtype=float)).tolist())

    all_x = []
    all_y = []
    all_c = []
    for row_pos, idx in zip(ypos, feature_indices):
        sv = shap_values[:, idx]
        fv_norm = normalized_feature_values(X_df.iloc[:, idx].to_numpy(dtype=float))
        all_x.append(sv)
        all_y.append(np.full(len(sv), row_pos) + stable_jitter(len(sv), seed=idx + 31))
        all_c.append(fv_norm)
    all_x = np.concatenate(all_x)
    all_y = np.concatenate(all_y)
    all_c = np.concatenate(all_c)
    sc = ax.scatter(all_x, all_y, c=all_c, cmap=ARTICLE_CMAP, s=7, alpha=0.72, linewidths=0, zorder=3)
    ax.axvline(0, color="#777777", linewidth=0.9)
    ax.set_yticks(ypos)
    ax.set_yticklabels(pretty_feature_names(features))
    ax.set_xlabel("SHAP value (impact on model output)")
    ax.set_ylim(-0.7, len(features) - 0.3)
    ax.grid(axis="x", color=GRID, linewidth=0.7, alpha=0.8)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color("#555555")
    cbar = fig.colorbar(sc, ax=ax, fraction=0.026, pad=0.02)
    cbar.set_label("Feature value")
    cbar.set_ticks([0, 1])
    cbar.set_ticklabels(["Low", "High"])

    add_article_frame(fig, "图 2：SHAP 全局特征贡献图")
    save_article_fig(fig, OUT_DIR / "fig2_global_shap_contribution")


def plot_dependence_grid(X_df: pd.DataFrame, shap_values: np.ndarray, imp_df: pd.DataFrame, topk: int = 6) -> None:
    set_style()
    features = imp_df["feature"].head(topk).tolist()
    ncols = 3
    nrows = math.ceil(topk / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(12.7, 7.5), squeeze=False)
    fig.subplots_adjust(left=0.065, right=0.965, bottom=0.075, top=0.89, wspace=0.36, hspace=0.45)

    for ax, feature in zip(axes.ravel(), features):
        idx = X_df.columns.get_loc(feature)
        x = X_df[feature].to_numpy(dtype=float)
        y = shap_values[:, idx].astype(float)
        c = normalized_feature_values(x)
        ymax = max(abs(np.nanpercentile(y, 1)), abs(np.nanpercentile(y, 99)))
        ax.axhspan(0, ymax * 1.2, color="#eaf6f3", alpha=0.65, zorder=0)
        ax.axhspan(-ymax * 1.2, 0, color="#f7ecec", alpha=0.65, zorder=0)
        sc = ax.scatter(x, y, c=c, cmap=ARTICLE_CMAP, s=9, alpha=0.72, linewidths=0)
        lx, ly = lowess_curve(x, y)
        if len(lx):
            ax.plot(lx, ly, color=RED, linewidth=1.3, label="Lowess curve")
            crossing = zero_crossing(lx, ly)
            if crossing is not None:
                ax.axvline(crossing, color=RED, linestyle="--", linewidth=0.8, alpha=0.75)
                ax.text(crossing, 0, f"{crossing:.2f}", color=RED, fontsize=7, ha="center", va="bottom")
        ax.axhline(0, color="#999999", linestyle="--", linewidth=0.8)
        ax.set_title(pretty_feature_name(feature), fontsize=9, pad=4)
        ax.set_xlabel("Feature value", fontsize=8)
        ax.set_ylabel("SHAP", fontsize=8)
        ax.tick_params(labelsize=7)
        clean_axis(ax)
        cbar = fig.colorbar(sc, ax=ax, fraction=0.035, pad=0.008)
        cbar.ax.tick_params(labelsize=6)
        ax.legend(frameon=False, loc="best", fontsize=7)

    for ax in axes.ravel()[len(features):]:
        ax.axis("off")

    add_article_frame(fig, "图 3：SHAP 单特征依赖图")
    save_article_fig(fig, OUT_DIR / "fig3_shap_dependence_grid")


def shap_corr_matrix(shap_values: np.ndarray, feature_indices: list[int]) -> np.ndarray:
    data = shap_values[:, feature_indices].astype(float)
    corr = np.corrcoef(data, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    return corr


def plot_main_interaction_and_matrix(X_df: pd.DataFrame, shap_values: np.ndarray, imp_df: pd.DataFrame, topk: int = 10) -> None:
    set_style()
    features = imp_df["feature"].head(topk).tolist()
    idxs = [X_df.columns.get_loc(f) for f in features]
    mean_abs = imp_df.set_index("feature").loc[features, "mean_abs_shap"].to_numpy(dtype=float)
    corr = shap_corr_matrix(shap_values, idxs)
    interaction_proxy = mean_abs * np.maximum(np.mean(np.abs(corr - np.eye(len(features))), axis=1), 0)

    fig = plt.figure(figsize=(12.4, 5.7))
    gs = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.35, 1.0], wspace=0.20, left=0.06, right=0.955, bottom=0.20, top=0.86)
    ax_bar = fig.add_subplot(gs[0, 0])
    y = np.arange(len(features))
    width = 0.38
    ax_bar.bar(y - width / 2, mean_abs, width=width, color=TEAL, label="Main effect (Mean |SHAP|)")
    ax_bar.bar(y + width / 2, interaction_proxy, width=width, color=RED, alpha=0.78, label="Interaction proxy")
    for i, (m, inter) in enumerate(zip(mean_abs, interaction_proxy)):
        ax_bar.text(i - width / 2, m, f"{m:.2f}", ha="center", va="bottom", fontsize=7, rotation=90)
        ax_bar.text(i + width / 2, inter, f"{inter:.2f}", ha="center", va="bottom", fontsize=7, rotation=90)
    ax_bar.set_xticks(y)
    ax_bar.set_xticklabels(pretty_feature_names(features), rotation=58, ha="right", fontsize=7)
    ax_bar.set_ylabel("Magnitude")
    ax_bar.set_title("All Features: Main vs Interaction", pad=8)
    ax_bar.legend(frameon=False, loc="upper right")
    clean_axis(ax_bar)

    ax_mat = fig.add_subplot(gs[0, 1])
    corr_abs = np.abs(corr)
    im = ax_mat.imshow(corr_abs, cmap=LinearSegmentedColormap.from_list("white_red", ["white", "#f0c8c8", RED]), vmin=0, vmax=1)
    ax_mat.set_xticks(np.arange(len(features)))
    ax_mat.set_yticks(np.arange(len(features)))
    ax_mat.set_xticklabels(pretty_feature_names(features), rotation=65, ha="right", fontsize=7)
    ax_mat.set_yticklabels(pretty_feature_names(features), fontsize=7)
    for i in range(len(features)):
        for j in range(len(features)):
            if i >= j:
                ax_mat.text(j, i, f"{corr[i, j]:.2f}", ha="center", va="center", fontsize=6, color="black")
    ax_mat.set_title("Feature interaction proxy matrix", pad=8)
    for spine in ax_mat.spines.values():
        spine.set_color("#555555")
    cbar = fig.colorbar(im, ax=ax_mat, fraction=0.046, pad=0.02)
    cbar.set_label("|corr(SHAP_i, SHAP_j)|", fontsize=8)
    cbar.ax.tick_params(labelsize=7)

    add_article_frame(fig, "图 4-5：主效应与交互效应对比图 / 特征交互效应复合矩阵图")
    save_article_fig(fig, OUT_DIR / "fig4_5_main_interaction_matrix")


def top_interaction_pairs(corr: np.ndarray, features: list[str], k: int = 6) -> list[tuple[int, int, float]]:
    pairs = []
    for i in range(len(features)):
        for j in range(i + 1, len(features)):
            pairs.append((i, j, abs(float(corr[i, j]))))
    pairs.sort(key=lambda t: t[2], reverse=True)
    return pairs[:k]


def zscore(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    std = np.nanstd(values)
    if not np.isfinite(std) or std == 0:
        return np.zeros_like(values)
    return (values - np.nanmean(values)) / std


def compact_feature_label(name: str) -> str:
    label = pretty_feature_name(name)
    replacements = {
        "Agri rolling mean": "Mean",
        "Agri rolling std": "Std",
        "Agri lag": "Lag",
        "Agri diff": "Diff",
        "Day-of-year": "DOY",
        "Weekday": "Wkday",
    }
    for old, new in replacements.items():
        label = label.replace(old, new)
    return label


def plot_interaction_scatter_grid(X_df: pd.DataFrame, shap_values: np.ndarray, imp_df: pd.DataFrame, topk: int = 8) -> None:
    set_style()
    features = imp_df["feature"].head(topk).tolist()
    idxs = [X_df.columns.get_loc(f) for f in features]
    corr = shap_corr_matrix(shap_values, idxs)
    pairs = top_interaction_pairs(corr, features, k=6)

    fig, axes = plt.subplots(2, 3, figsize=(11.8, 6.2), squeeze=False)
    fig.subplots_adjust(left=0.07, right=0.96, bottom=0.08, top=0.89, wspace=0.28, hspace=0.38)
    for ax, (i, j, strength) in zip(axes.ravel(), pairs):
        f1, f2 = features[i], features[j]
        idx1, idx2 = idxs[i], idxs[j]
        x = X_df[f1].to_numpy(dtype=float)
        color_value = X_df[f2].to_numpy(dtype=float)
        interaction_y = zscore(shap_values[:, idx1]) * zscore(shap_values[:, idx2]) * strength
        c = normalized_feature_values(color_value)
        sc = ax.scatter(x, interaction_y, c=c, cmap=ARTICLE_CMAP, s=10, alpha=0.72, linewidths=0)
        ax.axhline(0, color="#999999", linestyle="--", linewidth=0.8)
        for q in [0.25, 0.5, 0.75]:
            qx = float(np.nanquantile(x, q))
            ax.axvline(qx, color="#caa64a", linestyle="--", linewidth=0.8, alpha=0.8)
            ax.text(qx, 0, f"{qx:.2f}", rotation=90, va="bottom", ha="center", fontsize=7, color="#7a5d15")
        ax.set_title(f"{pretty_feature_name(f1)} x {pretty_feature_name(f2)}", fontsize=9.5)
        ax.set_xlabel(pretty_feature_name(f1))
        ax.set_ylabel("SHAP interaction proxy")
        clean_axis(ax)
        cbar = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.01)
        cbar.ax.tick_params(labelsize=7)
        cbar.set_label(pretty_feature_name(f2), fontsize=7)

    add_article_frame(fig, "图 6：SHAP 成对单特征交互散点图")
    save_article_fig(fig, OUT_DIR / "fig6_pair_interaction_scatter")


def plot_network_and_heatmap(X_df: pd.DataFrame, shap_values: np.ndarray, imp_df: pd.DataFrame, pred_df: pd.DataFrame, topk: int = 14) -> None:
    set_style()
    features = imp_df["feature"].head(topk).tolist()
    idxs = [X_df.columns.get_loc(f) for f in features]
    mean_abs = imp_df.set_index("feature").loc[features, "mean_abs_shap"].to_numpy(dtype=float)
    corr = shap_corr_matrix(shap_values, idxs)
    corr_abs = np.abs(corr)

    fig = plt.figure(figsize=(13.2, 6.2))
    gs = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.0, 1.42], wspace=0.22, left=0.035, right=0.965, bottom=0.10, top=0.88)
    ax_net = fig.add_subplot(gs[0, 0])
    right_gs = gs[0, 1].subgridspec(2, 1, height_ratios=[0.48, 4.0], hspace=0.03)
    ax_trace = fig.add_subplot(right_gs[0, 0])
    ax_heat = fig.add_subplot(right_gs[1, 0])

    angles = np.linspace(0, 2 * np.pi, len(features), endpoint=False) + np.pi / 18
    radius = 0.82
    xs = radius * np.cos(angles)
    ys = radius * np.sin(angles)
    edge_threshold = np.nanpercentile(corr_abs[np.triu_indices(len(features), k=1)], 72)
    for i in range(len(features)):
        for j in range(i + 1, len(features)):
            weight = corr_abs[i, j]
            if weight < edge_threshold:
                continue
            ax_net.plot(
                [xs[i], xs[j]],
                [ys[i], ys[j]],
                color=RED,
                alpha=0.12 + 0.45 * weight,
                linewidth=0.4 + 2.4 * weight,
                zorder=1,
            )
    size = 80 + 520 * (mean_abs / max(float(mean_abs.max()), 1e-9))
    ax_net.scatter(xs, ys, s=size, color=TEAL, edgecolor="#326f67", linewidth=0.9, alpha=0.85, zorder=3)
    for x, y, name in zip(xs, ys, features):
        lx, ly = x * 1.25, y * 1.25
        ha = "left" if lx > 0.15 else "right" if lx < -0.15 else "center"
        va = "bottom" if ly > 0.75 else "top" if ly < -0.75 else "center"
        ax_net.text(lx, ly, pretty_feature_name(name), ha=ha, va=va, fontsize=6.2)
    ax_net.set_title("Feature Impact & Interaction Network", fontsize=9, pad=2)
    ax_net.set_aspect("equal")
    ax_net.set_xlim(-1.42, 1.42)
    ax_net.set_ylim(-1.30, 1.30)
    ax_net.axis("off")

    heat_features = features[:10]
    heat_idxs = idxs[:10]
    order = np.argsort(pred_df["surrogate_pred"].to_numpy(dtype=float))
    pred_sorted = pred_df["surrogate_pred"].to_numpy(dtype=float)[order]
    ax_trace.plot(pred_sorted, color="black", linewidth=0.8)
    ax_trace.set_xlim(0, len(order) - 1)
    ax_trace.text(0.0, 0.72, "f(x)", transform=ax_trace.transAxes, ha="left", va="center", fontsize=9)
    ax_trace.axis("off")

    heat_raw = shap_values[:, heat_idxs].T[:, order]
    row_scale = np.nanpercentile(np.abs(heat_raw), 97, axis=1)
    row_scale = np.where(np.isfinite(row_scale) & (row_scale > 0), row_scale, 1.0)
    heat = heat_raw / row_scale[:, None]
    heat = np.clip(heat, -1, 1)
    im = ax_heat.imshow(heat, aspect="auto", cmap=ARTICLE_CMAP, vmin=-1, vmax=1)
    ax_heat.set_yticks(np.arange(len(heat_features)))
    ax_heat.set_yticklabels(pretty_feature_names(heat_features), fontsize=7)
    ax_heat.set_xlabel("Instances", fontsize=8)
    ax_heat.tick_params(axis="x", labelsize=7)
    ax_heat.set_title("SHAP heatmap", fontsize=9, pad=4)
    for spine in ax_heat.spines.values():
        spine.set_color("#555555")
    cbar = fig.colorbar(im, ax=ax_heat, fraction=0.025, pad=0.015)
    cbar.set_label("Row-normalized SHAP value", fontsize=8)
    cbar.ax.tick_params(labelsize=7)
    cbar.set_ticks([-1, 1])
    cbar.set_ticklabels(["Low", "High"])

    add_article_frame(fig, "图 7-8：SHAP 特征影响-交互网络图 / SHAP 热力图")
    save_article_fig(fig, OUT_DIR / "fig7_8_network_heatmap")


def plot_force_samples(X_df: pd.DataFrame, shap_values: np.ndarray, pred_df: pd.DataFrame, imp_df: pd.DataFrame, n_samples: int = 6) -> None:
    set_style()
    model_output = pred_df["surrogate_pred"].to_numpy(dtype=float)
    base_values = model_output - shap_values.sum(axis=1)
    base_value = float(np.nanmedian(base_values))
    quantile_positions = np.linspace(0.08, 0.92, n_samples)
    sample_ids = [int(np.nanargmin(np.abs(model_output - np.nanquantile(model_output, q)))) for q in quantile_positions]
    top_features = imp_df["feature"].head(12).tolist()
    top_idxs = [X_df.columns.get_loc(f) for f in top_features]

    fig, axes = plt.subplots(n_samples, 1, figsize=(12.8, 8.4), squeeze=False)
    fig.subplots_adjust(left=0.07, right=0.97, bottom=0.07, top=0.90, hspace=0.55)
    global_min = min(base_value, float(np.nanmin(model_output))) - 8
    global_max = max(base_value, float(np.nanmax(model_output))) + 8

    for ax, sample_id in zip(axes.ravel(), sample_ids):
        contributions = shap_values[sample_id, top_idxs].astype(float)
        order = np.argsort(np.abs(contributions))[::-1][:4]
        selected_sum = float(np.sum(contributions[order]))
        other_delta = float(model_output[sample_id] - base_value - selected_sum)
        items = [
            (
                compact_feature_label(top_features[rank]),
                float(X_df.iloc[sample_id][top_features[rank]]),
                float(contributions[rank]),
            )
            for rank in order
        ]
        if abs(other_delta) > 1e-6:
            items.append(("Other", np.nan, other_delta))

        current = base_value
        ax.axhline(0, color="#bbbbbb", linewidth=0.7)
        pos_level = 0
        neg_level = 0
        label_budget = 2
        for item_number, (label, value, delta) in enumerate(items):
            start = current
            end = current + delta
            color = RED if delta >= 0 else TEAL
            arrow = FancyArrowPatch(
                (start, 0),
                (end, 0),
                arrowstyle="-|>",
                mutation_scale=10,
                linewidth=5.4,
                color=color,
                alpha=0.85,
            )
            ax.add_patch(arrow)
            label_x = (start + end) / 2
            if delta >= 0:
                label_y = 0.34 + 0.16 * pos_level
                pos_level += 1
                leader_start = 0.08
            else:
                label_y = -0.34 - 0.16 * neg_level
                neg_level += 1
                leader_start = -0.08
            if item_number < label_budget:
                value_text = "" if not np.isfinite(value) else f" = {value:.2f}"
                ax.text(
                    label_x,
                    label_y,
                    f"{label}{value_text}",
                    ha="center",
                    va="center",
                    fontsize=6.0,
                    color=color,
                )
                ax.plot([label_x, label_x], [leader_start, label_y * 0.88], color=color, linewidth=0.45, alpha=0.55)
            current = end

        ax.axvline(base_value, color="#888888", linewidth=0.8)
        ax.axvline(model_output[sample_id], color="black", linewidth=0.9)
        close_markers = abs(model_output[sample_id] - base_value) < 15
        base_ha = "left" if close_markers and base_value > model_output[sample_id] else "right" if close_markers else "center"
        fx_ha = "right" if close_markers and model_output[sample_id] < base_value else "left" if close_markers else "center"
        ax.text(base_value, 0.98 if close_markers else 0.92, "base value", ha=base_ha, va="bottom", fontsize=7, color=MUTED)
        fx_y = 0.54 if close_markers else 0.92
        ax.text(model_output[sample_id], fx_y, f"f(x) = {model_output[sample_id]:.2f}", ha=fx_ha, va="bottom", fontsize=8, weight="bold")
        ax.set_xlim(global_min, global_max)
        ax.set_ylim(-1.10, 1.10)
        ax.set_yticks([])
        ax.set_xlabel("Model output")
        for spine in ["left", "right", "top"]:
            ax.spines[spine].set_visible(False)
        ax.grid(axis="x", color=GRID, linewidth=0.7, alpha=0.75)
        ax.set_axisbelow(True)

    fig.text(0.055, 0.925, "higher", color=RED, fontsize=8)
    fig.text(0.095, 0.925, "lower", color=TEAL, fontsize=8)
    add_article_frame(fig, "图 9：个体样本 SHAP 力图")
    save_article_fig(fig, OUT_DIR / "fig9_force_samples")


def main() -> None:
    ensure_dir(OUT_DIR)
    X_df, shap_values, imp_df, pred_df, metrics = load_generated_outputs()

    plot_model_validation(pred_df, metrics)
    plot_global_contribution(X_df, shap_values, imp_df)
    plot_dependence_grid(X_df, shap_values, imp_df)
    plot_main_interaction_and_matrix(X_df, shap_values, imp_df)
    plot_interaction_scatter_grid(X_df, shap_values, imp_df)
    plot_network_and_heatmap(X_df, shap_values, imp_df, pred_df)
    plot_force_samples(X_df, shap_values, pred_df, imp_df)

    print("=" * 68)
    print("文章风格 SHAP 图已完成")
    print(f"输出目录：{OUT_DIR}")
    print("=" * 68)


if __name__ == "__main__":
    main()
