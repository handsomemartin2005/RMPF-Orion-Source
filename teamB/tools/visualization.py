# -*- coding: utf-8 -*-
# teamB/tools/visualization.py
from __future__ import annotations

import os
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib

# 全局中文字体（Windows 基本都有：微软雅黑/黑体）
matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
matplotlib.rcParams["axes.unicode_minus"] = False  # 解决负号显示问题

# -------------------------
# 通用保存
# -------------------------
def _ensure_dir(p: str):
    os.makedirs(os.path.dirname(p), exist_ok=True)


def _save(fig_path: str):
    _ensure_dir(fig_path)
    plt.tight_layout()
    plt.savefig(fig_path, dpi=200)
    plt.close()


# -------------------------
# 你原本已有的三类图：保持接口不变
# -------------------------
def plot_power_series(y_wide_filled: pd.DataFrame, fig_path: str, title: str):
    d = y_wide_filled.copy()
    d["date"] = pd.to_datetime(d["date"])
    d = d.sort_values("date")

    plt.figure(figsize=(14, 4))
    for col in ["y_resident", "y_agri", "y_proxy_industry"]:
        if col in d.columns:
            plt.plot(d["date"], pd.to_numeric(d[col], errors="coerce"), label=col)
    plt.title(title)
    plt.legend()
    _save(fig_path)


def plot_corr_heatmap(corr_df: pd.DataFrame, fig_path: str, title: str):
    # corr_df: rows=y, cols=features
    plt.figure(figsize=(14, 4))
    M = corr_df.values
    plt.imshow(M, aspect="auto")
    plt.colorbar()
    plt.yticks(range(len(corr_df.index)), [str(x) for x in corr_df.index])
    plt.xticks(range(len(corr_df.columns)), [str(x) for x in corr_df.columns], rotation=90)
    plt.title(title)
    _save(fig_path)


def plot_window_score(win_df: pd.DataFrame, fig_path: str, title: str):
    d = win_df.copy()
    # 兼容字段名：end_date / date / window_end
    date_col = None
    for c in ["end_date", "date", "window_end"]:
        if c in d.columns:
            date_col = c
            break
    if date_col is None:
        raise ValueError("window df missing date column (end_date/date/window_end)")
    d[date_col] = pd.to_datetime(d[date_col], errors="coerce")
    d = d.sort_values(date_col)

    # 兼容分数列名
    score_col = None
    for c in ["score", "anomaly_score", "s"]:
        if c in d.columns:
            score_col = c
            break
    if score_col is None:
        # 没有就画第一列数值
        num_cols = [c for c in d.columns if c != date_col]
        score_col = num_cols[0]

    plt.figure(figsize=(14, 4))
    plt.plot(d[date_col], pd.to_numeric(d[score_col], errors="coerce"))
    # 可选阈值线
    if "tau" in d.columns:
        try:
            tau = float(d["tau"].iloc[0])
            plt.axhline(tau, linestyle="--")
        except Exception:
            pass
    plt.title(title)
    _save(fig_path)


# ============================================================
# ✅ 新增：多类型业务可视化（不引入新依赖）
# ============================================================

# 1) 缺失热力图：变量×时间（1=缺失）
def plot_missing_heatmap(master: pd.DataFrame, fig_path: str, cols: Optional[List[str]] = None, max_cols: int = 40):
    d = master.copy()
    d["date"] = pd.to_datetime(d["date"])
    d = d.sort_values("date")

    if cols is None:
        cols = [c for c in d.columns if c != "date"]
    cols = cols[:max_cols]

    M = d[cols].isna().astype(int).T.values
    plt.figure(figsize=(14, max(3, 0.28 * len(cols))))
    plt.imshow(M, aspect="auto")
    plt.yticks(range(len(cols)), cols)
    plt.xticks([])
    plt.title("缺失热力图（1=缺失）")
    _save(fig_path)


# 2) 缺失连续段长度分布（特别适合 proxy）
def plot_gap_len_hist(y_raw: pd.DataFrame, col: str, fig_path: str, treat_zero_as_missing: bool = True):
    d = y_raw.copy()
    d["date"] = pd.to_datetime(d["date"])
    d = d.sort_values("date")
    s = pd.to_numeric(d[col], errors="coerce")
    miss = s.isna() | ((s == 0) if treat_zero_as_missing else False)

    lens = []
    cur = 0
    for v in miss.values:
        if v:
            cur += 1
        else:
            if cur > 0:
                lens.append(cur)
            cur = 0
    if cur > 0:
        lens.append(cur)

    plt.figure(figsize=(10, 4))
    if len(lens) == 0:
        plt.text(0.5, 0.5, "无缺失段", ha="center", va="center")
    else:
        plt.hist(lens, bins=40)
        plt.yscale("log")
    plt.title(f"{col} 连续缺失段长度分布（log频数）")
    plt.xlabel("连续缺失天数")
    plt.ylabel("频数（log）")
    _save(fig_path)


# 3) 月份箱线图：季节性
def plot_month_box(y: pd.DataFrame, col: str, fig_path: str):
    d = y.copy()
    d["date"] = pd.to_datetime(d["date"])
    d["month"] = d["date"].dt.month
    data = [pd.to_numeric(d[d["month"] == m][col], errors="coerce").dropna().values for m in range(1, 13)]

    plt.figure(figsize=(12, 4))
    plt.boxplot(data, showfliers=False)
    plt.xticks(range(1, 13), [str(i) for i in range(1, 13)])
    plt.title(f"{col} 按月份箱线图（季节性）")
    plt.xlabel("月份")
    plt.ylabel(col)
    _save(fig_path)


# 4) Top 相关条形图：比热力图更适合业务阅读
def plot_corr_topbar(corr: pd.DataFrame, y_name: str, fig_path: str, topk: int = 10):
    corr = corr.copy()
    corr.index = corr.index.astype(str).str.strip()
    corr.columns = corr.columns.astype(str).str.strip()

    if y_name not in corr.index:
        return

    s = corr.loc[y_name].dropna()
    s = s.drop(index=y_name, errors="ignore")
    pos = s.sort_values(ascending=False).head(topk)
    neg = s.sort_values(ascending=True).head(topk)
    vals = pd.concat([neg, pos])
    labels = vals.index.astype(str)

    plt.figure(figsize=(10, 6))
    plt.barh(range(len(vals)), vals.values)
    plt.yticks(range(len(vals)), labels)
    plt.axvline(0, linestyle="--")
    plt.title(f"{y_name} Top相关（负{topk}+正{topk}）")
    _save(fig_path)


# 5) 气象驱动图：散点 + 分箱均值曲线（看非线性）
def plot_driver_scatter_binned(master: pd.DataFrame, y_col: str, x_col: str, fig_path: str, n_bins: int = 20):
    d = master.copy()
    d["date"] = pd.to_datetime(d["date"])
    d = d.sort_values("date")

    x = pd.to_numeric(d[x_col], errors="coerce")
    y = pd.to_numeric(d[y_col], errors="coerce")
    m = np.isfinite(x.values) & np.isfinite(y.values)
    x = x[m]
    y = y[m]
    if len(x) < 50:
        return

    plt.figure(figsize=(10, 5))
    plt.scatter(x.values, y.values, s=6, alpha=0.25)

    # 分箱均值曲线
    q = np.linspace(0, 1, n_bins + 1)
    bins = np.quantile(x.values, q)
    # 去重（防止重复边界）
    bins = np.unique(bins)
    if len(bins) >= 5:
        ids = np.digitize(x.values, bins[1:-1], right=True)
        bx = []
        by = []
        for k in range(ids.min(), ids.max() + 1):
            sel = ids == k
            if sel.sum() < 10:
                continue
            bx.append(np.mean(x.values[sel]))
            by.append(np.mean(y.values[sel]))
        if len(bx) >= 3:
            plt.plot(bx, by, linewidth=2)

    plt.title(f"驱动关系：{x_col} vs {y_col}（散点+分箱均值）")
    plt.xlabel(x_col)
    plt.ylabel(y_col)
    _save(fig_path)


# 6) 异常事件时间线：把事件“画在时间轴上”
def plot_anomaly_timeline(events: pd.DataFrame, fig_path: str, series: str = "y_proxy_industry"):
    if events is None or len(events) == 0:
        return
    e = events.copy()
    if "series" in e.columns:
        e = e[e["series"] == series]
    if e.empty:
        return

    e["start_date"] = pd.to_datetime(e["start_date"], errors="coerce")
    e["end_date"] = pd.to_datetime(e["end_date"], errors="coerce")
    e = e.dropna(subset=["start_date", "end_date"]).sort_values("start_date")

    types = list(e["type"].astype(str).unique())
    y_map = {t: i for i, t in enumerate(types)}

    plt.figure(figsize=(14, 3 + 0.25 * len(types)))
    for _, r in e.iterrows():
        y = y_map[str(r["type"])]
        plt.plot([r["start_date"], r["end_date"]], [y, y], linewidth=3)
    plt.yticks(range(len(types)), types)
    plt.title(f"异常事件时间线（{series}）")
    _save(fig_path)


# 7) 权重分布 + 权重时间线
def plot_weight_hist(win: pd.DataFrame, fig_path: str, weight_col: str = "weight"):
    if win is None or len(win) == 0 or weight_col not in win.columns:
        return
    w = pd.to_numeric(win[weight_col], errors="coerce").dropna()
    if w.empty:
        return
    plt.figure(figsize=(10, 4))
    plt.hist(w.values, bins=40)
    plt.title("窗口权重分布")
    plt.xlabel("weight")
    plt.ylabel("count")
    _save(fig_path)


def plot_weight_timeline(win: pd.DataFrame, fig_path: str, date_col: str = "end_date", weight_col: str = "weight"):
    if win is None or len(win) == 0 or date_col not in win.columns or weight_col not in win.columns:
        return
    d = win.copy()
    d[date_col] = pd.to_datetime(d[date_col], errors="coerce")
    d = d.dropna(subset=[date_col]).sort_values(date_col)
    plt.figure(figsize=(14, 4))
    plt.plot(d[date_col], pd.to_numeric(d[weight_col], errors="coerce"))
    plt.title("窗口权重时间线")
    plt.xlabel("date")
    plt.ylabel("weight")
    _save(fig_path)