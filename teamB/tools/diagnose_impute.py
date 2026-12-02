# -*- coding: utf-8 -*-
# src/02_curator/teamB_jiaozuo/tools/diagnose_impute.py
from __future__ import annotations

from typing import Tuple, List, Dict
import numpy as np
import pandas as pd


def robust_trend(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window=window, center=True, min_periods=max(3, window // 2)).median()


def mad(x: np.ndarray) -> float:
    x = x[~np.isnan(x)]
    if x.size == 0:
        return np.nan
    med = np.median(x)
    return np.median(np.abs(x - med)) + 1e-12


def winsorize_by_mad(series: pd.Series, trend: pd.Series, c: float) -> pd.Series:
    r = series - trend
    m = mad(r.to_numpy(dtype=float))
    lo, hi = -c * m, c * m
    r_clip = np.clip(r, lo, hi)
    return trend + r_clip


def _contiguous_segments(mask: np.ndarray) -> List[tuple]:
    segs = []
    start = None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        if (not v or i == len(mask) - 1) and start is not None:
            end = i if (v and i == len(mask) - 1) else i - 1
            segs.append((start, end))
            start = None
    return segs


def diagnose_and_impute_power(
    y_wide: pd.DataFrame,
    trend_window: int,
    spike_mad_k: float,
    winsor_mad_c: float,
    min_missing_segment_len: int,
    treat_zero_as_missing: bool,
    max_gap_days: int = 7,  # ✅ 新增：连续缺失超过该阈值的段，不补全（保持NaN）
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    改进点（针对你现在的“长缺失被补成规则锯齿/栅栏”的问题）：
    - 先识别连续缺失段
    - 段长 > max_gap_days：不补全（保持NaN），并记录事件 Long_Missing_Skipped
    - 段长 <= max_gap_days：按原逻辑补全（趋势 + 同周几残差中位数）
    """
    df = y_wide.sort_values("date").copy()
    if not pd.api.types.is_datetime64_any_dtype(df["date"]):
        df["date"] = pd.to_datetime(df["date"])

    y_cols = ["y_resident", "y_agri", "y_proxy_industry"]
    events: List[Dict[str, object]] = []

    for col in y_cols:
        s = df[col].astype(float)

        # Missing / Zero detection
        if treat_zero_as_missing:
            miss_mask = s.isna() | (s.fillna(0) == 0)
        else:
            miss_mask = s.isna()

        segs = _contiguous_segments(miss_mask.to_numpy())

        # ✅ 标记：哪些缺失位置允许补（短缺口）
        allow_fill = np.zeros(len(df), dtype=bool)

        for a, b in segs:
            L = b - a + 1
            if L >= min_missing_segment_len:
                if L > max_gap_days:
                    # ✅ 长缺失段：记录，但不补
                    events.append({
                        "series": col,
                        "start_date": str(df.loc[a, "date"])[:10],
                        "end_date": str(df.loc[b, "date"])[:10],
                        "type": "Long_Missing_Skipped",
                        "severity": int(L),
                        "suggested_action": f"连续缺失>{max_gap_days}天：保持缺失，不进行补全；训练时可剔除/降权该段",
                    })
                else:
                    # ✅ 短缺口：允许补（仍记录 Missing_or_Zero）
                    events.append({
                        "series": col,
                        "start_date": str(df.loc[a, "date"])[:10],
                        "end_date": str(df.loc[b, "date"])[:10],
                        "type": "Missing_or_Zero",
                        "severity": int(L),
                        "suggested_action": "趋势+同周几残差中位数补全（保守）",
                    })
                    allow_fill[a:b + 1] = True
            else:
                # 小于 min_missing_segment_len 的段：允许补（不额外记录事件，避免报告太噪）
                if L <= max_gap_days:
                    allow_fill[a:b + 1] = True
                else:
                    # 极端：min_missing_segment_len 比 max_gap_days 大时，仍应尊重 max_gap_days
                    pass

        # Spike detection (MAD around trend) —— 对原始序列做检测即可（不改变）
        tr = robust_trend(s, trend_window)
        r = (s - tr).to_numpy(dtype=float)
        m = mad(r)
        if np.isfinite(m):
            spike = np.abs(r) > spike_mad_k * m
            idxs = np.where(spike)[0]
            for i in idxs:
                events.append({
                    "series": col,
                    "start_date": str(df.loc[i, "date"])[:10],
                    "end_date": str(df.loc[i, "date"])[:10],
                    "type": "Gaussian_Spike",
                    "severity": float(np.abs(r[i]) / (m + 1e-12)),
                    "suggested_action": "winsorize或训练窗口降权",
                })

        # Conservative impute for missing/zero —— ✅ 只对 allow_fill 的缺失点补
        s2 = s.copy()

        # 用于趋势：把0当缺失（按你的原逻辑）
        tr2 = robust_trend(s2.replace(0, np.nan) if treat_zero_as_missing else s2, trend_window)

        wd = df["date"].dt.dayofweek
        resid = (s2 - tr2)
        wd_med = resid.groupby(wd).median()

        # 预计算：各周几的原序列中位数（用于 base 仍为 NaN 的兜底）
        wd_level = s2.groupby(wd).median()

        for i in range(len(df)):
            is_miss = pd.isna(s2.iloc[i]) or (treat_zero_as_missing and s2.iloc[i] == 0)

            # ✅ 不允许补：直接跳过，保持 NaN/0（但上面 zero 已经视为 miss）
            if is_miss and (not allow_fill[i]):
                # 若 treat_zero_as_missing=True 且原值是0，我们也保持为 NaN（避免0再污染）
                s2.iloc[i] = np.nan
                continue

            # ✅ 允许补：按原逻辑补
            if is_miss and allow_fill[i]:
                base = tr2.iloc[i]
                adj = wd_med.get(wd.iloc[i], 0.0)
                if pd.isna(base):
                    base = wd_level.get(wd.iloc[i], np.nan)
                s2.iloc[i] = float(base + (0.0 if pd.isna(adj) else adj))

        # winsorize spikes（更稳）—— 注意：NaN 保留，不会被 clip 改掉
        s2 = winsorize_by_mad(s2, robust_trend(s2, trend_window), c=winsor_mad_c)

        df[col] = s2

    df["y_total"] = df[["y_resident", "y_agri", "y_proxy_industry"]].sum(axis=1, min_count=1)
    events_df = pd.DataFrame(events).sort_values(["series", "start_date", "type"])
    return df, events_df