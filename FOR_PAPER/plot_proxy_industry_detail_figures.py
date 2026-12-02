# -*- coding: utf-8 -*-
"""Create paper-ready detailed figures for the proxy-industry load section."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from scipy.stats import pearsonr


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = PROJECT_ROOT / "teamC_aurora" / "outputs" / "prediction" / "y_proxy_industry" / "pred_20260313_025516"
CORR_PATH = PROJECT_ROOT / "teamB" / "outputs" / "run_teamB_jiaozuo_20260228_184032" / "reports" / "corr_primary.csv"
MASTER_PATH = PROJECT_ROOT / "teamB" / "outputs" / "run_teamB_jiaozuo_20260228_184032" / "processed" / "master_daily_filled.parquet"
OUT_DIR = PROJECT_ROOT / "FOR_PAPER" / "figs" / "proxy_industry_detail"

FIG_DPI = 360
TEXT = "#202020"
MUTED = "#666666"
GRID = "#E8E8E8"
OBS = "#4F4F4F"
PROXY = "#E15759"
PROXY_LIGHT = "#F2A1A4"
TEAL = "#4FA79B"
RED = "#A33A3A"

FEATURE_LABELS = {
    "y_proxy_industry": "代理工商业负荷",
    "wind_mean": "平均风速",
    "precip_sum": "累计降水",
    "cloud_mean": "平均云量",
    "temp_min": "最低气温",
    "rad_sum": "太阳辐射",
    "sun_sum": "日照时长",
    "pres_mean": "平均气压",
    "evap_sum": "累计蒸发",
    "rh_mean": "相对湿度",
    "temp_mean": "平均气温",
    "feels_mean": "体感温度",
    "temp_max": "最高气温",
}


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


def save_fig(fig: plt.Figure, stem: str) -> None:
    ensure_dir(OUT_DIR)
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=FIG_DPI, bbox_inches="tight")
    fig.savefig(OUT_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def clean_axis(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.8, alpha=0.9)
    ax.set_axisbelow(True)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#555555")
    ax.spines["bottom"].set_color("#555555")


def load_proxy_corr_summary() -> pd.DataFrame:
    corr = pd.read_csv(CORR_PATH, index_col=0)
    values = corr.loc["y_proxy_industry"].dropna().astype(float)
    df = pd.DataFrame(
        {
            "feature": values.index,
            "feature_label": [FEATURE_LABELS.get(k, k) for k in values.index],
            "pearson_r": values.values,
        }
    )
    df["abs_r"] = df["pearson_r"].abs()
    df["sign"] = np.where(df["pearson_r"] >= 0, "正相关", "负相关")
    df["color"] = np.where(df["pearson_r"] >= 0, RED, TEAL)
    return df.sort_values("abs_r", ascending=False).reset_index(drop=True)


def corr_axis_limit(values: pd.Series) -> float:
    return float(values.abs().max() * 1.22)


def significance_stars(p_value: float) -> str:
    if not np.isfinite(p_value):
        return ""
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return ""


def compute_proxy_corr_matrix(features: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_parquet(MASTER_PATH)
    cols = ["y_proxy_industry", *features]
    data = df.loc[df["y_proxy_industry"].notna(), cols].apply(pd.to_numeric, errors="coerce")

    corr = pd.DataFrame(np.eye(len(cols)), index=cols, columns=cols, dtype=float)
    pvals = pd.DataFrame(np.zeros((len(cols), len(cols))), index=cols, columns=cols, dtype=float)
    for row in cols:
        for col in cols:
            if row == col:
                corr.loc[row, col] = 1.0
                pvals.loc[row, col] = 0.0
                continue

            pair = data[[row, col]].dropna()
            if len(pair) < 3 or pair[row].std() == 0 or pair[col].std() == 0:
                corr.loc[row, col] = np.nan
                pvals.loc[row, col] = np.nan
            else:
                r, p_value = pearsonr(pair[row], pair[col])
                corr.loc[row, col] = r
                pvals.loc[row, col] = p_value
    return corr, pvals


def draw_corr_bubble_matrix(
    corr: pd.DataFrame,
    pvals: pd.DataFrame,
    stem: str,
    figsize: tuple[float, float],
) -> None:
    labels = [FEATURE_LABELS.get(col, col) for col in corr.columns]
    n = len(labels)
    cmap = LinearSegmentedColormap.from_list("corr_blue_red", ["#274BDB", "#FFFFFF", "#E51616"])
    norm = TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=1.0)

    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_aspect("equal")

    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(labels, rotation=90, ha="center", va="bottom")
    ax.set_yticklabels(labels)
    ax.xaxis.tick_top()
    ax.tick_params(axis="both", length=0, pad=6)

    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", color="#D7D7D7", linewidth=0.72)
    ax.tick_params(which="minor", bottom=False, left=False)

    for spine in ax.spines.values():
        spine.set_visible(False)

    for i, row in enumerate(corr.index):
        for j, col in enumerate(corr.columns):
            r = corr.loc[row, col]
            if not np.isfinite(r):
                continue
            if i <= j:
                size = 1450 * abs(r) + 28
                ax.scatter(
                    j,
                    i,
                    s=size,
                    c=[cmap(norm(r))],
                    edgecolor="white",
                    linewidth=0.8,
                    zorder=3,
                )
                stars = significance_stars(pvals.loc[row, col])
                if stars:
                    ax.text(j, i, stars, ha="center", va="center", fontsize=7.0, color=TEXT, weight="bold", zorder=4)
            else:
                alpha = 0.30 + 0.70 * min(abs(r), 1.0)
                ax.text(
                    j,
                    i,
                    f"{r:.2f}",
                    ha="center",
                    va="center",
                    fontsize=7.7,
                    color=cmap(norm(r)),
                    alpha=alpha,
                    weight="bold" if abs(r) >= 0.30 else "normal",
                )

    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.02)
    cbar.set_label("Pearson相关系数", fontsize=8)
    cbar.ax.tick_params(labelsize=7)
    save_fig(fig, stem)


def load_prediction() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    fit = pd.read_csv(RUN_DIR / "fit_1step.csv")
    fut = pd.read_csv(RUN_DIR / "forecast_future.csv")
    metrics = json.loads((RUN_DIR / "metrics.json").read_text(encoding="utf-8"))

    fit["date"] = pd.to_datetime(fit["date"])
    fut["date"] = pd.to_datetime(fut["date"])
    for col in ["y_true", "y_fit_1step", "robust_weight"]:
        if col in fit.columns:
            fit[col] = pd.to_numeric(fit[col], errors="coerce")
    fit["is_observed"] = pd.to_numeric(fit.get("is_observed", 1), errors="coerce").fillna(1).astype(int)
    fit["robust_weight"] = fit.get("robust_weight", pd.Series(1.0, index=fit.index)).fillna(1.0)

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
    return f"MAE={metrics['MAE']:.2f}   RMSE={metrics['RMSE']:.2f}   MAPE={metrics['MAPE(%)']:.2f}%"


def compute_local_metrics(df: pd.DataFrame) -> dict:
    err = df["y_fit_1step"] - df["y_true"]
    return {
        "MAE": float(err.abs().mean()),
        "RMSE": float(np.sqrt(np.mean(err**2))),
        "MAPE(%)": float(np.mean(err.abs() / df["y_true"].abs()) * 100.0),
    }


def add_metric_box(ax: plt.Axes, metrics: dict, loc: tuple[float, float] = (0.01, 0.08)) -> None:
    ax.text(
        loc[0],
        loc[1],
        metric_text(metrics),
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        color=MUTED,
        fontsize=8.2,
        bbox={
            "facecolor": "white",
            "edgecolor": "none",
            "alpha": 0.82,
            "boxstyle": "round,pad=0.18",
        },
    )


def plot_correlation_bar() -> None:
    df = load_proxy_corr_summary().sort_values("abs_r", ascending=True)

    fig, ax = plt.subplots(figsize=(7.4, 4.5))
    y = np.arange(len(df))
    ax.barh(y, df["pearson_r"], color=df["color"], alpha=0.92, height=0.62)
    ax.axvline(0, color="#777777", linewidth=1.0, linestyle=(0, (3, 3)))
    ax.set_yticks(y)
    ax.set_yticklabels(df["feature_label"])
    ax.set_xlim(-corr_axis_limit(df["pearson_r"]), corr_axis_limit(df["pearson_r"]))
    ax.set_xlabel("Pearson相关系数")
    clean_axis(ax, grid_axis="x")

    for yi, v in enumerate(df["pearson_r"]):
        ha = "left" if v >= 0 else "right"
        offset = 0.012 if v >= 0 else -0.012
        ax.text(v + offset, yi, f"{v:+.2f}", va="center", ha=ha, fontsize=8, color=MUTED)

    from matplotlib.patches import Patch

    ax.legend(
        handles=[
            Patch(facecolor=RED, label="正相关"),
            Patch(facecolor=TEAL, label="负相关"),
        ],
        loc="lower right",
        frameon=False,
        ncol=2,
    )
    save_fig(fig, "paper_fig13_proxy_corr_bar")


def plot_correlation_bar_modern() -> None:
    df = load_proxy_corr_summary()
    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    y = np.arange(len(df))
    ax.barh(y, df["pearson_r"], color=df["color"], height=0.50, alpha=0.88)
    ax.scatter(df["pearson_r"], y, s=28 + df["abs_r"] * 150, color=df["color"], edgecolor="white", linewidth=0.8, zorder=3)
    ax.axvspan(-0.1, 0.1, color="#F6F6F6", zorder=0)
    ax.axvline(0, color="#777777", linewidth=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels(df["feature_label"])
    ax.invert_yaxis()
    ax.set_xlim(-corr_axis_limit(df["pearson_r"]), corr_axis_limit(df["pearson_r"]))
    ax.set_xlabel("Pearson相关系数")
    clean_axis(ax, grid_axis="x")

    for yi, v in enumerate(df["pearson_r"]):
        offset = 0.018 if v >= 0 else -0.018
        ha = "left" if v >= 0 else "right"
        ax.text(v + offset, yi, f"{v:+.2f}", va="center", ha=ha, fontsize=8, color=MUTED)

    ax.text(0.02, 1.02, "按绝对相关强度排序", transform=ax.transAxes, ha="left", va="bottom", fontsize=8, color=MUTED)
    save_fig(fig, "paper_fig13_proxy_corr_bar_modern")


def plot_correlation_lollipop() -> None:
    df = load_proxy_corr_summary()
    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    y = np.arange(len(df))
    for yi, row in df.iterrows():
        ax.hlines(yi, 0, row["pearson_r"], color=row["color"], linewidth=2.4, alpha=0.72)
    ax.scatter(
        df["pearson_r"],
        y,
        s=70 + df["abs_r"] * 260,
        color=df["color"],
        edgecolor="white",
        linewidth=1.0,
        zorder=3,
    )
    ax.axvline(0, color="#777777", linewidth=1.0, linestyle=(0, (3, 3)))
    ax.set_yticks(y)
    ax.set_yticklabels(df["feature_label"])
    ax.invert_yaxis()
    ax.set_xlim(-corr_axis_limit(df["pearson_r"]), corr_axis_limit(df["pearson_r"]))
    ax.set_xlabel("Pearson相关系数")
    clean_axis(ax, grid_axis="x")

    for yi, v in enumerate(df["pearson_r"]):
        offset = 0.018 if v >= 0 else -0.018
        ha = "left" if v >= 0 else "right"
        ax.text(v + offset, yi, f"{v:+.2f}", va="center", ha=ha, fontsize=8, color=MUTED)

    save_fig(fig, "paper_fig13_proxy_corr_lollipop")


def plot_correlation_bubble() -> None:
    df = load_proxy_corr_summary()
    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    y = np.arange(len(df))
    sizes = 90 + (df["abs_r"] / df["abs_r"].max()) * 520
    ax.scatter(
        df["pearson_r"],
        y,
        s=sizes,
        color=df["color"],
        alpha=0.74,
        edgecolor="white",
        linewidth=1.1,
        zorder=3,
    )
    ax.axvline(0, color="#777777", linewidth=1.0, linestyle=(0, (3, 3)))
    ax.set_yticks(y)
    ax.set_yticklabels(df["feature_label"])
    ax.invert_yaxis()
    ax.set_xlim(-corr_axis_limit(df["pearson_r"]), corr_axis_limit(df["pearson_r"]))
    ax.set_xlabel("Pearson相关系数")
    clean_axis(ax, grid_axis="x")

    for yi, v in enumerate(df["pearson_r"]):
        offset = 0.026 if v >= 0 else -0.026
        ha = "left" if v >= 0 else "right"
        ax.text(v + offset, yi, f"{v:+.2f}", va="center", ha=ha, fontsize=8, color=MUTED)

    ax.text(
        0.02,
        1.02,
        "气泡大小表示 |r|，颜色表示相关方向",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8,
        color=MUTED,
    )
    save_fig(fig, "paper_fig13_proxy_corr_bubble")


def plot_correlation_heatmap() -> None:
    df = load_proxy_corr_summary()
    values = df["pearson_r"].to_numpy()[:, None]
    cmap = LinearSegmentedColormap.from_list("corr_teal_red", [TEAL, "white", RED])
    norm = TwoSlopeNorm(vmin=-0.45, vcenter=0.0, vmax=0.45)

    fig, ax = plt.subplots(figsize=(4.6, 5.1))
    im = ax.imshow(values, aspect="auto", cmap=cmap, norm=norm)
    ax.set_yticks(np.arange(len(df)))
    ax.set_yticklabels(df["feature_label"])
    ax.set_xticks([0])
    ax.set_xticklabels(["Pearson r"])
    ax.tick_params(axis="both", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for yi, v in enumerate(df["pearson_r"]):
        ax.text(0, yi, f"{v:+.2f}", ha="center", va="center", fontsize=8.2, color=TEXT)

    cbar = fig.colorbar(im, ax=ax, shrink=0.88, pad=0.04)
    cbar.set_label("相关系数", fontsize=8)
    cbar.ax.tick_params(labelsize=7)
    save_fig(fig, "paper_fig13_proxy_corr_heatmap")


def plot_correlation_signed_groups() -> None:
    df = load_proxy_corr_summary()
    neg = df[df["pearson_r"] < 0].copy().sort_values("abs_r", ascending=True)
    pos = df[df["pearson_r"] >= 0].copy().sort_values("abs_r", ascending=True)

    fig, axes = plt.subplots(ncols=2, figsize=(7.8, 4.6), sharex=False, constrained_layout=True)
    for ax, part, color, title in [
        (axes[0], neg, TEAL, "负相关变量"),
        (axes[1], pos, RED, "正相关变量"),
    ]:
        y = np.arange(len(part))
        ax.barh(y, part["abs_r"], color=color, alpha=0.86, height=0.58)
        ax.set_yticks(y)
        ax.set_yticklabels(part["feature_label"])
        ax.set_xlim(0, df["abs_r"].max() * 1.22)
        ax.set_xlabel("|Pearson r|")
        ax.set_title(title, loc="left", fontsize=10, pad=6)
        clean_axis(ax, grid_axis="x")
        for yi, v in enumerate(part["pearson_r"]):
            ax.text(abs(v) + 0.012, yi, f"{v:+.2f}", va="center", ha="left", fontsize=8, color=MUTED)

    save_fig(fig, "paper_fig13_proxy_corr_signed_groups")


def plot_correlation_bubble_matrix() -> None:
    all_features = [feature for feature in FEATURE_LABELS if feature != "y_proxy_industry"]
    corr, pvals = compute_proxy_corr_matrix(all_features)
    draw_corr_bubble_matrix(
        corr,
        pvals,
        stem="paper_fig13_proxy_corr_matrix_bubble_full",
        figsize=(8.8, 8.1),
    )


def plot_correlation_bubble_matrix_top8() -> None:
    top_features = load_proxy_corr_summary().head(8)["feature"].tolist()
    corr, pvals = compute_proxy_corr_matrix(top_features)
    draw_corr_bubble_matrix(
        corr,
        pvals,
        stem="paper_fig13_proxy_corr_matrix_bubble_top8",
        figsize=(7.4, 6.7),
    )


def plot_fit_full() -> None:
    fit, _, metrics = load_prediction()
    d = fit.loc[fit["is_observed"].eq(1) & fit["y_true"].notna()].sort_values("date").copy()
    pred = fit.loc[eval_mask(fit)].sort_values("date").copy()

    fig, ax = plt.subplots(figsize=(8.2, 3.8))
    ax.plot(d["date"], d["y_true"], color=OBS, linewidth=1.1, alpha=0.86, label="真实值")
    ax.plot(pred["date"], pred["y_fit_1step"], color=PROXY, linewidth=1.55, label="一步预测")
    ax.set_ylabel("日电量")
    ax.set_xlabel("日期")
    add_metric_box(ax, metrics, loc=(0.01, 0.08))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.legend(loc="upper right", frameon=False, ncol=2, handlelength=2.4)
    clean_axis(ax)
    save_fig(fig, "paper_fig14_proxy_fit_full")


def plot_fit_last120() -> None:
    fit, _, metrics = load_prediction()
    pred = fit.loc[eval_mask(fit)].sort_values("date").tail(120).copy()
    start, end = pred["date"].min(), pred["date"].max()
    d = fit.loc[
        fit["is_observed"].eq(1)
        & fit["y_true"].notna()
        & fit["date"].between(start, end)
    ].sort_values("date")

    fig, ax = plt.subplots(figsize=(8.2, 3.5))
    ax.plot(d["date"], d["y_true"], color=OBS, linewidth=1.25, alpha=0.88, label="真实值")
    ax.plot(pred["date"], pred["y_fit_1step"], color=PROXY, linewidth=1.65, label="一步预测")
    ax.set_ylabel("日电量")
    ax.set_xlabel("日期")
    add_metric_box(ax, metrics, loc=(0.01, 0.08))
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=15))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    ax.legend(loc="upper right", frameon=False, ncol=2, handlelength=2.4)
    clean_axis(ax)
    save_fig(fig, "paper_fig15_proxy_fit_last120")


def plot_fit_good_window() -> None:
    fit, _, _ = load_prediction()
    start = pd.Timestamp("2024-10-11")
    end = pd.Timestamp("2025-01-08")
    pred = fit.loc[eval_mask(fit) & fit["date"].between(start, end)].sort_values("date").copy()
    d = fit.loc[
        fit["is_observed"].eq(1)
        & fit["y_true"].notna()
        & fit["date"].between(start, end)
    ].sort_values("date")

    fig, ax = plt.subplots(figsize=(8.2, 3.5))
    ax.plot(d["date"], d["y_true"], color=OBS, linewidth=1.25, alpha=0.88, label="\u771f\u5b9e\u503c")
    ax.plot(pred["date"], pred["y_fit_1step"], color=PROXY, linewidth=1.65, label="\u4e00\u6b65\u9884\u6d4b")
    ax.set_title("\u4ee3\u7406\u5de5\u5546\u4e1a\u8d1f\u8377\u5c40\u90e8\u62df\u5408\u793a\u4f8b", loc="left", fontsize=10, weight="bold", pad=4)
    ax.set_ylabel("\u65e5\u7535\u91cf")
    ax.set_xlabel("\u65e5\u671f")
    add_metric_box(ax, compute_local_metrics(pred), loc=(0.01, 0.08))
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=15))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    ax.legend(loc="upper right", frameon=False, ncol=2, handlelength=2.4)
    clean_axis(ax)
    save_fig(fig, "paper_fig15b_proxy_fit_good_window")


def plot_future_7day() -> None:
    fit, fut, metrics = load_prediction()
    pred = fit.loc[eval_mask(fit)].sort_values("date").tail(18).copy()
    hist = fit.loc[
        fit["is_observed"].eq(1)
        & fit["y_true"].notna()
        & fit["date"].between(pred["date"].min(), pred["date"].max())
    ].sort_values("date")
    forecast_start = fut["date"].min()

    fig, ax = plt.subplots(figsize=(8.2, 3.5))
    ax.plot(hist["date"], hist["y_true"], color=OBS, linewidth=1.35, alpha=0.9, label="真实值")
    ax.plot(pred["date"], pred["y_fit_1step"], color=PROXY_LIGHT, linewidth=1.45, alpha=0.92, label="历史一步预测")
    ax.plot(
        fut["date"],
        fut["pred_point"],
        color=PROXY,
        linewidth=1.75,
        marker="o",
        markersize=3.2,
        label="未来7天预测",
    )
    ax.fill_between(fut["date"], fut["pred_p10"], fut["pred_p90"], color=PROXY, alpha=0.16, linewidth=0, label="P10--P90区间")
    ax.axvline(forecast_start, color="#999999", linewidth=0.9, linestyle=(0, (3, 3)))
    ax.text(forecast_start, 0.86, "预测起点", transform=ax.get_xaxis_transform(), ha="left", va="top", fontsize=7.5, color=MUTED)

    ax.set_ylabel("日电量")
    ax.set_xlabel("日期（2025年）")
    add_metric_box(ax, metrics, loc=(0.01, 0.08))
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=4))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.63, 1.12),
        frameon=False,
        ncol=4,
        handlelength=2.0,
        columnspacing=1.3,
        borderaxespad=0.0,
    )
    clean_axis(ax)
    save_fig(fig, "paper_fig16_proxy_forecast_7day")


def write_summary() -> None:
    ensure_dir(OUT_DIR)
    fit, fut, metrics = load_prediction()
    corr = pd.read_csv(CORR_PATH, index_col=0).loc["y_proxy_industry"].dropna().astype(float)
    pd.DataFrame(
        {
            "feature": corr.index,
            "feature_label": [FEATURE_LABELS.get(k, k) for k in corr.index],
            "pearson_r": corr.values,
            "abs_r": corr.abs().values,
        }
    ).sort_values("abs_r", ascending=False).to_csv(
        OUT_DIR / "proxy_industry_correlation_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pd.DataFrame(
        [
            {
                "MAE": metrics["MAE"],
                "RMSE": metrics["RMSE"],
                "MAPE(%)": metrics["MAPE(%)"],
                "eval_points": metrics.get("eval_points"),
                "fit_start": fit.loc[eval_mask(fit), "date"].min().date().isoformat(),
                "fit_end": fit.loc[eval_mask(fit), "date"].max().date().isoformat(),
                "forecast_start": fut["date"].min().date().isoformat(),
                "forecast_end": fut["date"].max().date().isoformat(),
            }
        ]
    ).to_csv(OUT_DIR / "proxy_industry_prediction_summary.csv", index=False, encoding="utf-8-sig")


def main() -> None:
    set_style()
    plot_correlation_bar()
    plot_correlation_bar_modern()
    plot_correlation_lollipop()
    plot_correlation_bubble()
    plot_correlation_heatmap()
    plot_correlation_signed_groups()
    plot_correlation_bubble_matrix()
    plot_correlation_bubble_matrix_top8()
    plot_fit_full()
    plot_fit_last120()
    plot_fit_good_window()
    plot_future_7day()
    write_summary()
    print(f"Saved proxy-industry detailed figures to: {OUT_DIR}")


if __name__ == "__main__":
    main()
