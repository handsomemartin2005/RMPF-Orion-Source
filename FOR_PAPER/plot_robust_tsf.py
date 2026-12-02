# -*- coding: utf-8 -*-
"""
RobustTSF 高级可视化脚本
- 已将 CSV 路径和输出目录写死在脚本顶部
- 直接运行：python plot_robust_tsf_advanced.py

输出：
1) score_vs_tau_advanced.png
2) weight_over_time_advanced.png
3) robust_tsf_summary_publication.png
4) top_abnormal_windows.csv
5) low_weight_windows.csv
6) summary.txt
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

# ============================================================
# 1. 路径配置：这里直接改
# ============================================================
PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEAM_B_RUN = "run_teamB_jiaozuo_YYYYMMDD_HHMMSS"

CSV_PATH = str(PROJECT_ROOT / "teamB" / "outputs" / TEAM_B_RUN / "processed" / "window_scores_and_weights.csv")
OUT_DIR = str(PROJECT_ROOT / "FOR_PAPER" / "figs" / "robustTSF")

# ============================================================
# 2. 可视化参数
# ============================================================
TOPK_ANNOTATE = 8       # 图中标注最异常/最低权重窗口的个数
TOPK_EXPORT = 30        # 导出异常窗口数量
SMOOTH_WINDOW = 21      # 平滑窗口，仅用于展示趋势
FIG_DPI = 220

# 高级一点、适合论文/汇报的配色
COLORS = {
    "score": "#2B6CB0",         # 深蓝
    "score_smooth": "#63B3ED",  # 浅蓝
    "tau": "#DD6B20",           # 橙色
    "abnormal": "#E53E3E",      # 红色
    "abnormal_fill": "#FED7D7", # 浅红底
    "weight": "#6B46C1",        # 紫色
    "weight_fill": "#E9D8FD",   # 浅紫底
    "weight_ref": "#9F7AEA",    # 淡紫
    "grid": "#CBD5E0",
    "text": "#1A202C",
    "spine": "#A0AEC0",
    "bg": "#FFFFFF",
}

def set_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [
            "Microsoft YaHei", "SimHei", "Noto Sans CJK SC",
            "Arial Unicode MS", "DejaVu Sans"
        ],
        "axes.unicode_minus": False,
        "figure.facecolor": COLORS["bg"],
        "axes.facecolor": COLORS["bg"],
        "axes.edgecolor": COLORS["spine"],
        "axes.labelcolor": COLORS["text"],
        "xtick.color": COLORS["text"],
        "ytick.color": COLORS["text"],
        "text.color": COLORS["text"],
        "axes.titlesize": 15,
        "axes.titleweight": "bold",
        "axes.labelsize": 11.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.5,
        "figure.dpi": FIG_DPI,
        "savefig.dpi": FIG_DPI,
        "savefig.facecolor": COLORS["bg"],
        "axes.grid": False,
    })

def ensure_dir(path: str) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p

def load_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    required_cols = [
        "window_start", "window_end", "label_start", "label_end",
        "score", "tau", "weight"
    ]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"CSV 缺少必要列: {missing}")

    for col in ["window_start", "window_end", "label_start", "label_end"]:
        df[col] = pd.to_datetime(df[col], errors="coerce")

    for col in ["score", "tau", "weight"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.sort_values("label_start").reset_index(drop=True)
    df = df.dropna(subset=["label_start", "score", "tau", "weight"]).reset_index(drop=True)

    eps = 1e-8
    df["severity_ratio"] = df["score"] / np.maximum(df["tau"], eps)   # >1 表示超过阈值
    df["margin"] = df["score"] - df["tau"]
    df["is_abnormal"] = df["score"] > df["tau"]
    df["score_smooth"] = df["score"].rolling(SMOOTH_WINDOW, center=True, min_periods=1).mean()
    df["weight_smooth"] = df["weight"].rolling(SMOOTH_WINDOW, center=True, min_periods=1).mean()

    return df

def format_date_axis(ax) -> None:
    locator = mdates.AutoDateLocator(minticks=6, maxticks=12)
    formatter = mdates.ConciseDateFormatter(locator)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(formatter)

def beautify_ax(ax) -> None:
    ax.grid(True, axis="y", linestyle="--", linewidth=0.7, alpha=0.55, color=COLORS["grid"])
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(COLORS["spine"])
    ax.spines["bottom"].set_color(COLORS["spine"])
    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)

def contiguous_segments(mask: np.ndarray) -> list[tuple[int, int]]:
    """返回 True 连续区间 [start, end]（闭区间索引）"""
    segments = []
    start = None
    for i, flag in enumerate(mask):
        if flag and start is None:
            start = i
        elif (not flag) and start is not None:
            segments.append((start, i - 1))
            start = None
    if start is not None:
        segments.append((start, len(mask) - 1))
    return segments

def annotate_top_points(ax, df: pd.DataFrame, sort_col: str, topk: int, y_col: str, mode: str) -> None:
    if df.empty:
        return

    top_df = df.nlargest(topk, sort_col).copy() if mode == "high" else df.nsmallest(topk, sort_col).copy()
    top_df = top_df.sort_values("label_start")

    for i, (_, row) in enumerate(top_df.iterrows()):
        x = row["label_start"]
        y = row[y_col]
        label = x.strftime("%Y-%m-%d")
        dy = 10 if i % 2 == 0 else -14
        va = "bottom" if dy > 0 else "top"

        ax.annotate(
            label,
            xy=(x, y),
            xytext=(0, dy),
            textcoords="offset points",
            ha="center",
            va=va,
            fontsize=8,
            color=COLORS["text"],
            arrowprops=dict(arrowstyle="-", color="#718096", lw=0.8, alpha=0.85),
            bbox=dict(boxstyle="round,pad=0.18", fc="#FFFFFF", ec="#E2E8F0", alpha=0.95)
        )

def save_rank_tables(df: pd.DataFrame, out_dir: Path) -> None:
    abnormal = df.sort_values(["severity_ratio", "score"], ascending=False).head(TOPK_EXPORT).copy()
    abnormal.insert(0, "rank", range(1, len(abnormal) + 1))
    abnormal.to_csv(out_dir / "top_abnormal_windows.csv", index=False, encoding="utf-8-sig")

    low_weight = df.sort_values(["weight", "score"], ascending=[True, False]).head(TOPK_EXPORT).copy()
    low_weight.insert(0, "rank", range(1, len(low_weight) + 1))
    low_weight.to_csv(out_dir / "low_weight_windows.csv", index=False, encoding="utf-8-sig")

def plot_score_vs_tau(df: pd.DataFrame, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(14.5, 5.8))
    x = df["label_start"]

    # 高亮异常区间
    segments = contiguous_segments(df["is_abnormal"].to_numpy())
    for i, (s, e) in enumerate(segments):
        ax.axvspan(
            x.iloc[s], x.iloc[e],
            color=COLORS["abnormal_fill"],
            alpha=0.45,
            label="异常区间 (score > tau)" if i == 0 else None
        )

    # 曲线
    ax.plot(x, df["score"], color=COLORS["score"], lw=1.8, alpha=0.92, label="异常分数 score")
    ax.plot(
        x, df["score_smooth"],
        color=COLORS["score_smooth"], lw=2.3, alpha=0.95,
        label=f"score 平滑趋势 ({SMOOTH_WINDOW}窗)"
    )
    ax.plot(x, df["tau"], color=COLORS["tau"], lw=1.8, linestyle=(0, (6, 3)), label="阈值 tau")

    # 超阈值点
    abnormal_df = df[df["is_abnormal"]].copy()
    if not abnormal_df.empty:
        ax.scatter(
            abnormal_df["label_start"], abnormal_df["score"],
            s=22, color=COLORS["abnormal"], edgecolor="white", linewidth=0.45,
            zorder=4, label="超阈值窗口"
        )
        annotate_top_points(ax, abnormal_df, sort_col="severity_ratio", topk=TOPK_ANNOTATE, y_col="score", mode="high")

    # 只在异常区间填充 score 和 tau 之间
    ax.fill_between(
        x,
        df["tau"].to_numpy(),
        df["score"].to_numpy(),
        where=df["score"].to_numpy() > df["tau"].to_numpy(),
        color=COLORS["abnormal"],
        alpha=0.16,
        interpolate=True,
    )

    ax.set_title("RobustTSF 异常分数与阈值对比")
    ax.set_xlabel("预测标签起始时间")
    ax.set_ylabel("分数值")
    format_date_axis(ax)
    beautify_ax(ax)

    '''
    info = (
        f"窗口数: {len(df)}    "
        f"异常窗口: {int(df['is_abnormal'].sum())}    "
        f"异常占比: {df['is_abnormal'].mean() * 100:.2f}%"
    )
    ax.text(
        0.01, 0.98, info,
        transform=ax.transAxes,
        ha="left", va="top", fontsize=9.5,
        bbox=dict(boxstyle="round,pad=0.28", fc="#F7FAFC", ec="#E2E8F0", alpha=0.97)
    )
    '''

    ax.legend(loc="upper right", frameon=True, fancybox=True, framealpha=0.94, edgecolor="#E2E8F0")
    fig.tight_layout()
    fig.savefig(out_dir / "score_vs_tau_advanced.png", bbox_inches="tight")
    plt.close(fig)

def plot_weight_over_time(df: pd.DataFrame, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(14.5, 5.8))
    x = df["label_start"]

    low_mask = df["weight"].to_numpy() < 1.0
    segments = contiguous_segments(low_mask)
    for i, (s, e) in enumerate(segments):
        ax.axvspan(
            x.iloc[s], x.iloc[e],
            color=COLORS["weight_fill"],
            alpha=0.42,
            label="降权区间 (weight < 1)" if i == 0 else None
        )

    ax.plot(x, df["weight"], color=COLORS["weight"], lw=1.9, alpha=0.92, label="窗口权重 weight")
    ax.plot(
        x, df["weight_smooth"],
        color=COLORS["weight_ref"], lw=2.2, alpha=0.95,
        label=f"weight 平滑趋势 ({SMOOTH_WINDOW}窗)"
    )
    ax.axhline(1.0, color="#718096", lw=1.3, linestyle=(0, (4, 3)), alpha=0.95, label="满权参考线")

    low_df = df[df["weight"] < 1.0].copy()
    if not low_df.empty:
        ax.scatter(
            low_df["label_start"], low_df["weight"],
            s=22, color="#805AD5", edgecolor="white", linewidth=0.45,
            zorder=4, label="降权窗口"
        )
        annotate_top_points(ax, low_df, sort_col="weight", topk=TOPK_ANNOTATE, y_col="weight", mode="low")

    ax.fill_between(
        x,
        df["weight"].to_numpy(),
        np.ones(len(df)),
        where=low_mask,
        color=COLORS["weight_fill"],
        alpha=0.34,
        interpolate=True,
    )

    ymin = max(0.0, float(df["weight"].min()) - 0.06)
    ymax = min(1.06, max(1.02, float(df["weight"].max()) + 0.03))
    ax.set_ylim(ymin, ymax)

    ax.set_title("RobustTSF 样本权重随时间变化")
    ax.set_xlabel("预测标签起始时间")
    ax.set_ylabel("权重值")
    format_date_axis(ax)
    beautify_ax(ax)

    '''
    info = (
        f"平均权重: {df['weight'].mean():.4f}    "
        f"最低权重: {df['weight'].min():.4f}    "
        f"降权窗口: {(df['weight'] < 1).sum()}"
    )
    ax.text(
        0.01, 0.98, info,
        transform=ax.transAxes,
        ha="left", va="top", fontsize=9.5,
        bbox=dict(boxstyle="round,pad=0.28", fc="#FAF5FF", ec="#E9D8FD", alpha=0.97)
    )
    '''

    ax.legend(loc="lower right", frameon=True, fancybox=True, framealpha=0.94, edgecolor="#E2E8F0")
    fig.tight_layout()
    fig.savefig(out_dir / "weight_over_time_advanced.png", bbox_inches="tight")
    plt.close(fig)

def plot_publication_summary(df: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(
        2, 1, figsize=(15.2, 8.9), sharex=True,
        gridspec_kw={"height_ratios": [1.18, 1.0], "hspace": 0.12}
    )
    x = df["label_start"]

    # 上图：score & tau
    ax1 = axes[0]
    segments = contiguous_segments(df["is_abnormal"].to_numpy())
    for i, (s, e) in enumerate(segments):
        ax1.axvspan(
            x.iloc[s], x.iloc[e],
            color=COLORS["abnormal_fill"], alpha=0.45,
            label="异常区间" if i == 0 else None
        )
    ax1.plot(x, df["score"], color=COLORS["score"], lw=1.7, alpha=0.9)
    ax1.plot(x, df["score_smooth"], color=COLORS["score_smooth"], lw=2.4, alpha=0.96)
    ax1.plot(x, df["tau"], color=COLORS["tau"], lw=1.7, linestyle=(0, (6, 3)))
    ax1.fill_between(
        x,
        df["tau"].to_numpy(),
        df["score"].to_numpy(),
        where=df["score"].to_numpy() > df["tau"].to_numpy(),
        color=COLORS["abnormal"],
        alpha=0.15,
        interpolate=True
    )
    abnormal_df = df[df["is_abnormal"]]
    if not abnormal_df.empty:
        ax1.scatter(
            abnormal_df["label_start"], abnormal_df["score"],
            s=18, color=COLORS["abnormal"], edgecolor="white", linewidth=0.4, zorder=5
        )

    ax1.set_ylabel("score / tau")
    ax1.set_title("RobustTSF 异常评分与样本权重总览", pad=12)
    beautify_ax(ax1)

    handles = [
        Line2D([0], [0], color=COLORS["score"], lw=1.9, label="score"),
        Line2D([0], [0], color=COLORS["score_smooth"], lw=2.4, label="score trend"),
        Line2D([0], [0], color=COLORS["tau"], lw=1.8, linestyle=(0, (6, 3)), label="tau"),
        Patch(facecolor=COLORS["abnormal_fill"], edgecolor="none", alpha=0.45, label="abnormal span"),
    ]
    ax1.legend(handles=handles, loc="upper right", frameon=True, fancybox=True,
               framealpha=0.94, edgecolor="#E2E8F0")

    # 下图：weight
    ax2 = axes[1]
    low_mask = df["weight"].to_numpy() < 1.0
    segments = contiguous_segments(low_mask)
    for i, (s, e) in enumerate(segments):
        ax2.axvspan(
            x.iloc[s], x.iloc[e],
            color=COLORS["weight_fill"], alpha=0.45,
            label="降权区间" if i == 0 else None
        )
    ax2.plot(x, df["weight"], color=COLORS["weight"], lw=1.8, alpha=0.92)
    ax2.plot(x, df["weight_smooth"], color=COLORS["weight_ref"], lw=2.3, alpha=0.95)
    ax2.axhline(1.0, color="#718096", lw=1.2, linestyle=(0, (4, 3)))
    low_df = df[df["weight"] < 1.0]
    if not low_df.empty:
        ax2.scatter(
            low_df["label_start"], low_df["weight"],
            s=18, color="#805AD5", edgecolor="white", linewidth=0.4, zorder=5
        )
    ax2.fill_between(
        x,
        df["weight"].to_numpy(),
        np.ones(len(df)),
        where=low_mask,
        color=COLORS["weight_fill"],
        alpha=0.32,
        interpolate=True
    )
    ax2.set_ylabel("weight")
    ax2.set_xlabel("预测标签起始时间")
    ax2.set_ylim(max(0.0, float(df["weight"].min()) - 0.06), 1.05)
    beautify_ax(ax2)
    format_date_axis(ax2)

    '''
    abnormal_ratio = df["is_abnormal"].mean() * 100
    note = (
        f"说明：上图展示每个滑动窗口的异常分数 score 与阈值 tau 的关系；"
        f"下图展示由异常评分映射得到的样本权重。当前数据中异常窗口占比为 {abnormal_ratio:.2f}% ，"
        f"权重越低表示该窗口越可能受到异常扰动影响。"
    )
    fig.text(
        0.5, 0.012, note,
        ha="center", va="bottom", fontsize=9.6, color="#4A5568"
    )
    '''

    #fig.tight_layout(rect=[0, 0.03, 1, 1])
    fig.tight_layout()
    fig.savefig(out_dir / "robust_tsf_summary_publication.png", bbox_inches="tight")
    plt.close(fig)

def print_summary(df: pd.DataFrame, out_dir: Path) -> None:
    tau_unique = np.unique(np.round(df["tau"].dropna().to_numpy(), 10))
    tau_desc = f"{tau_unique[0]:.6f}" if len(tau_unique) == 1 else f"多个 tau（共 {len(tau_unique)} 个）"

    lines = [
        "=" * 68,
        "RobustTSF 可视化统计摘要",
        "=" * 68,
        f"CSV_PATH              : {CSV_PATH}",
        f"OUT_DIR               : {out_dir}",
        f"窗口总数               : {len(df)}",
        f"时间范围               : {df['label_start'].min().date()} ~ {df['label_start'].max().date()}",
        f"tau                   : {tau_desc}",
        f"score 均值            : {df['score'].mean():.6f}",
        f"score 最大值          : {df['score'].max():.6f}",
        f"weight 均值           : {df['weight'].mean():.6f}",
        f"weight 最小值         : {df['weight'].min():.6f}",
        f"异常窗口数(score>tau) : {int(df['is_abnormal'].sum())}",
        f"异常窗口占比          : {df['is_abnormal'].mean() * 100:.2f}%",
        f"降权窗口数(weight<1)  : {(df['weight'] < 1).sum()}",
        "=" * 68,
    ]
    text = "\n".join(lines)
    print(text)
    (out_dir / "summary.txt").write_text(text, encoding="utf-8")

def main() -> None:
    set_style()
    out_dir = ensure_dir(OUT_DIR)
    df = load_data(CSV_PATH)
    print_summary(df, out_dir)
    save_rank_tables(df, out_dir)
    plot_score_vs_tau(df, out_dir)
    plot_weight_over_time(df, out_dir)
    plot_publication_summary(df, out_dir)
    print("\n已完成：高级版 RobustTSF 图已输出到 ->", out_dir)

if __name__ == "__main__":
    main()
