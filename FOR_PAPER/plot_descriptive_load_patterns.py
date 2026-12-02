# -*- coding: utf-8 -*-
"""Generate paper-ready descriptive plots for three load series."""

from __future__ import annotations

from pathlib import Path

import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = PROJECT_ROOT / "teamB" / "outputs" / "run_teamB_jiaozuo_20260228_184032"
DATA_PATH = RUN_DIR / "processed" / "y_wide_filled.parquet"
EVENT_PATH = RUN_DIR / "reports" / "anomaly_events.csv"
OUT_DIR = PROJECT_ROOT / "FOR_PAPER" / "figs" / "descriptive"
TEXT = "#202020"
MUTED = "#666666"
GRID = "#E8E8E8"

SERIES = [
    ("y_resident", "居民负荷", "#4E79A7"),
    ("y_agri", "农业负荷", "#59A14F"),
    ("y_proxy_industry", "代理工商业负荷", "#E15759"),
]


def setup_style() -> None:
    matplotlib.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "Arial Unicode MS",
        "DejaVu Sans",
    ]
    matplotlib.rcParams["axes.unicode_minus"] = False
    matplotlib.rcParams["figure.dpi"] = 160
    matplotlib.rcParams["savefig.dpi"] = 320
    matplotlib.rcParams["axes.linewidth"] = 0.8
    matplotlib.rcParams["xtick.major.width"] = 0.8
    matplotlib.rcParams["ytick.major.width"] = 0.8


def save_figure(fig: plt.Figure, *stems: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for stem in stems:
        fig.savefig(OUT_DIR / f"{stem}.png", bbox_inches="tight")
        fig.savefig(OUT_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def load_data() -> pd.DataFrame:
    df = pd.read_parquet(DATA_PATH).copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")
    for col, _, _ in SERIES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def plot_temporal_patterns(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(
        nrows=3,
        ncols=1,
        figsize=(8.4, 7.2),
        sharex=True,
        constrained_layout=True,
    )

    date_min = df["date"].min()
    date_max = df["date"].max()
    for ax, (col, label, color) in zip(axes, SERIES):
        s = df[col]
        rolling = s.rolling(window=30, min_periods=7).mean()
        valid = df.loc[s.notna(), "date"]

        if len(valid) and valid.min() > date_min:
            ax.axvspan(date_min, valid.min(), color="#f2f2f2", zorder=0)
            ax.text(
                valid.min(),
                0.92,
                "该场景前期连续缺失",
                transform=ax.get_xaxis_transform(),
                ha="left",
                va="top",
                fontsize=8,
                color="#666666",
            )

        ax.plot(df["date"], s, color=color, linewidth=0.55, alpha=0.28, label="日负荷")
        ax.plot(df["date"], rolling, color=color, linewidth=1.65, label="30日滚动均值")
        ax.set_ylabel("日电量", fontsize=9)
        ax.set_title(label, loc="left", fontsize=10, pad=4)
        ax.grid(axis="y", color="#dddddd", linewidth=0.6, alpha=0.7)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        mean = s.mean()
        std = s.std()
        cv = std / mean if mean else np.nan
        p95 = s.quantile(0.95)
        stats = f"均值={mean:.1f}  P95={p95:.1f}  CV={cv:.2f}"
        ax.text(
            0.01,
            0.88,
            stats,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8,
            color="#444444",
        )

    axes[0].legend(
        loc="upper right",
        ncol=2,
        frameon=False,
        fontsize=8,
        handlelength=2.6,
    )
    axes[-1].set_xlim(date_min, date_max)
    axes[-1].xaxis.set_major_locator(mdates.YearLocator())
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[-1].set_xlabel("日期", fontsize=9)
    save_figure(fig, "load_time_patterns_faceted")


def plot_annual_mean_volatility(df: pd.DataFrame) -> None:
    annual = []
    for col, label, _ in SERIES:
        tmp = df[["date", col]].dropna().copy()
        tmp["year"] = tmp["date"].dt.year
        g = tmp.groupby("year")[col].agg(["mean", "std", "count"]).reset_index()
        g["cv"] = g["std"] / g["mean"]
        g["series"] = label
        annual.append(g)
    annual_df = pd.concat(annual, ignore_index=True)

    fig, axes = plt.subplots(
        nrows=3,
        ncols=1,
        figsize=(8.4, 6.8),
        sharex=True,
        constrained_layout=True,
    )

    for ax, (col, label, color) in zip(axes, SERIES):
        g = annual_df[annual_df["series"] == label].copy()
        years = g["year"].to_numpy()
        means = g["mean"].to_numpy()
        cvs = g["cv"].to_numpy()

        ax.bar(years, means, color=color, alpha=0.18, width=0.68, label="年均日电量")
        ax.plot(years, means, color=color, linewidth=1.6, marker="o", markersize=3.2)
        ax.set_title(label, loc="left", fontsize=10, pad=4)
        ax.set_ylabel("均值", fontsize=9)
        ax.grid(axis="y", color="#dddddd", linewidth=0.6, alpha=0.7)
        ax.spines["top"].set_visible(False)

        ax2 = ax.twinx()
        ax2.plot(
            years,
            cvs,
            color="#4d4d4d",
            linewidth=1.2,
            marker="s",
            markersize=3.0,
            linestyle="--",
            label="变异系数",
        )
        ax2.set_ylabel("CV", fontsize=9, color="#4d4d4d")
        ax2.tick_params(axis="y", colors="#4d4d4d")
        ax2.spines["top"].set_visible(False)

    axes[0].legend(loc="upper left", frameon=False, fontsize=8)
    axes[-1].set_xticks(range(df["date"].dt.year.min(), df["date"].dt.year.max() + 1))
    axes[-1].set_xlabel("年份", fontsize=9)
    save_figure(fig, "load_annual_mean_volatility")
    annual_df.to_csv(OUT_DIR / "annual_mean_volatility.csv", index=False, encoding="utf-8-sig")


def get_monthly_data(df: pd.DataFrame, col: str) -> list[np.ndarray]:
    tmp = df[["date", col]].dropna().copy()
    tmp["month"] = tmp["date"].dt.month
    return [tmp.loc[tmp["month"] == m, col].to_numpy() for m in range(1, 13)]


def setup_month_axis(ax: plt.Axes, label: str) -> None:
    ax.set_title(label, loc="left", fontsize=10, pad=4)
    ax.set_ylabel("日电量", fontsize=9)
    ax.set_xlim(0.45, 12.55)
    ax.grid(axis="y", color=GRID, linewidth=0.65, alpha=0.9)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def valid_values(values: np.ndarray) -> np.ndarray:
    return values[np.isfinite(values)]


def draw_half_violin(
    ax: plt.Axes,
    month: int,
    values: np.ndarray,
    color: str,
    side: str = "left",
    width: float = 0.32,
    alpha: float = 0.22,
) -> None:
    values = valid_values(values)
    if len(values) == 0:
        return
    if len(values) == 1 or np.std(values) == 0:
        x0, x1 = (month - width, month) if side == "left" else (month, month + width)
        ax.hlines(values[0], x0, x1, color=color, linewidth=1.0, alpha=0.7)
        return

    y_grid = np.linspace(values.min(), values.max(), 180)
    density = gaussian_kde(values)(y_grid)
    density = density / density.max() * width
    if side == "left":
        ax.fill_betweenx(
            y_grid,
            month - density,
            month,
            facecolor=color,
            edgecolor=color,
            linewidth=0.75,
            alpha=alpha,
            zorder=2,
        )
    else:
        ax.fill_betweenx(
            y_grid,
            month,
            month + density,
            facecolor=color,
            edgecolor=color,
            linewidth=0.75,
            alpha=alpha,
            zorder=2,
        )


def draw_iqr_marker(ax: plt.Axes, x: float, values: np.ndarray) -> None:
    values = valid_values(values)
    if len(values) == 0:
        return
    q1, median, q3 = np.quantile(values, [0.25, 0.5, 0.75])
    ax.vlines(x, q1, q3, color=TEXT, linewidth=1.0, zorder=4)
    ax.scatter(
        [x],
        [median],
        s=14,
        color=TEXT,
        edgecolor="white",
        linewidth=0.45,
        zorder=5,
    )


def draw_compact_box(ax: plt.Axes, month: int, values: np.ndarray, color: str) -> None:
    values = valid_values(values)
    if len(values) == 0:
        return
    p10, q1, median, q3, p90 = np.quantile(values, [0.10, 0.25, 0.50, 0.75, 0.90])
    box_left = month + 0.08
    box_width = 0.24
    ax.vlines(month + 0.20, p10, p90, color=MUTED, linewidth=0.8, zorder=3)
    ax.add_patch(
        plt.Rectangle(
            (box_left, q1),
            box_width,
            q3 - q1,
            facecolor=color,
            edgecolor=color,
            linewidth=0.8,
            alpha=0.20,
            zorder=4,
        )
    )
    ax.hlines(median, box_left, box_left + box_width, color=TEXT, linewidth=1.05, zorder=5)


def plot_monthly_raincloud(df: pd.DataFrame) -> None:
    rng = np.random.default_rng(20260228)
    fig, axes = plt.subplots(
        nrows=3,
        ncols=1,
        figsize=(8.4, 7.2),
        sharex=True,
        constrained_layout=True,
    )

    for ax, (col, label, color) in zip(axes, SERIES):
        data = get_monthly_data(df, col)
        for month, values in enumerate(data, start=1):
            values = valid_values(values)
            if len(values) == 0:
                continue

            draw_half_violin(ax, month, values, color, side="left", width=0.32, alpha=0.22)
            jitter = np.clip(rng.normal(0, 0.055, len(values)), -0.13, 0.13)
            ax.scatter(
                month + 0.10 + jitter,
                values,
                s=7,
                color=color,
                alpha=0.16,
                linewidths=0,
                zorder=1,
            )
            draw_iqr_marker(ax, month + 0.29, values)

        setup_month_axis(ax, label)

    axes[-1].set_xticks(range(1, 13))
    axes[-1].set_xlabel("月份", fontsize=9)
    save_figure(
        fig,
        "load_monthly_seasonality_raincloud",
        "load_monthly_seasonality_box",
    )


def plot_monthly_violin(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(
        nrows=3,
        ncols=1,
        figsize=(8.4, 7.2),
        sharex=True,
        constrained_layout=True,
    )

    for ax, (col, label, color) in zip(axes, SERIES):
        data = [valid_values(values) for values in get_monthly_data(df, col)]
        positions = [month for month, values in enumerate(data, start=1) if len(values)]
        plot_data = [values for values in data if len(values)]
        vp = ax.violinplot(
            plot_data,
            positions=positions,
            widths=0.72,
            showmeans=False,
            showmedians=False,
            showextrema=False,
        )
        for body in vp["bodies"]:
            body.set_facecolor(color)
            body.set_edgecolor(color)
            body.set_linewidth(0.8)
            body.set_alpha(0.24)

        for month, values in zip(positions, plot_data):
            draw_iqr_marker(ax, month, values)

        setup_month_axis(ax, label)

    axes[-1].set_xticks(range(1, 13))
    axes[-1].set_xlabel("月份", fontsize=9)
    save_figure(fig, "load_monthly_seasonality_violin")


def plot_monthly_violin_box(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(
        nrows=3,
        ncols=1,
        figsize=(8.4, 7.2),
        sharex=True,
        constrained_layout=True,
    )

    for ax, (col, label, color) in zip(axes, SERIES):
        data = get_monthly_data(df, col)
        for month, values in enumerate(data, start=1):
            draw_half_violin(ax, month, values, color, side="left", width=0.34, alpha=0.24)
            draw_compact_box(ax, month, values, color)

        setup_month_axis(ax, label)

    axes[-1].set_xticks(range(1, 13))
    axes[-1].set_xlabel("月份", fontsize=9)
    save_figure(fig, "load_monthly_seasonality_violin_box")


def plot_monthly_quantile_band(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(
        nrows=3,
        ncols=1,
        figsize=(8.4, 7.0),
        sharex=True,
        constrained_layout=True,
    )

    months = np.arange(1, 13)
    for ax, (col, label, color) in zip(axes, SERIES):
        data = get_monthly_data(df, col)
        quantiles = np.array(
            [
                np.quantile(valid_values(values), [0.10, 0.25, 0.50, 0.75, 0.90])
                if len(valid_values(values))
                else [np.nan] * 5
                for values in data
            ]
        )
        p10, q1, median, q3, p90 = quantiles.T
        ax.fill_between(months, p10, p90, color=color, alpha=0.10, linewidth=0)
        ax.fill_between(months, q1, q3, color=color, alpha=0.22, linewidth=0)
        ax.plot(months, median, color=color, linewidth=1.75, marker="o", markersize=3.2)
        ax.plot(months, p10, color=color, linewidth=0.7, alpha=0.35, linestyle="--")
        ax.plot(months, p90, color=color, linewidth=0.7, alpha=0.35, linestyle="--")
        setup_month_axis(ax, label)

    axes[-1].set_xticks(range(1, 13))
    axes[-1].set_xlabel("月份", fontsize=9)
    save_figure(fig, "load_monthly_seasonality_quantile_band")


def plot_monthly_seasonality(df: pd.DataFrame) -> None:
    plot_monthly_raincloud(df)
    plot_monthly_violin(df)
    plot_monthly_violin_box(df)
    plot_monthly_quantile_band(df)


def write_summary(df: pd.DataFrame) -> None:
    rows = []
    for col, label, _ in SERIES:
        s = df[col]
        valid = df.loc[s.notna(), "date"]
        rows.append(
            {
                "series": label,
                "column": col,
                "start_date": valid.min().date().isoformat() if len(valid) else "",
                "end_date": valid.max().date().isoformat() if len(valid) else "",
                "non_missing_days": int(s.notna().sum()),
                "missing_rate": float(s.isna().mean()),
                "mean": float(s.mean()),
                "std": float(s.std()),
                "cv": float(s.std() / s.mean()),
                "p05": float(s.quantile(0.05)),
                "median": float(s.quantile(0.50)),
                "p95": float(s.quantile(0.95)),
                "max": float(s.max()),
            }
        )

    summary = pd.DataFrame(rows)
    summary.to_csv(OUT_DIR / "load_descriptive_summary.csv", index=False, encoding="utf-8-sig")

    if EVENT_PATH.exists():
        events = pd.read_csv(EVENT_PATH)
        events.groupby(["series", "type"]).size().reset_index(name="count").to_csv(
            OUT_DIR / "load_quality_event_counts.csv",
            index=False,
            encoding="utf-8-sig",
        )


def main() -> None:
    setup_style()
    df = load_data()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plot_temporal_patterns(df)
    plot_annual_mean_volatility(df)
    plot_monthly_seasonality(df)
    write_summary(df)
    print(f"Saved descriptive figures to: {OUT_DIR}")


if __name__ == "__main__":
    main()
