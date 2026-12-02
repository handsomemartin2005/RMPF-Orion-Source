# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Literal, Optional, Dict

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# 依赖：trendfilter_modify 必须能被 import（确保 src/ 在 PYTHONPATH 或 PyCharm Sources Root）
try:
    # 正常情况：trendfilter_modify 自身导入链不写 src.xxx
    from trendfilter_modify import trend_filter
except Exception:
    # 兜底：兼容 trendfilter_modify 内部还在写 "from src.trendfilter_modify..." 的老写法
    from src.trendfilter_modify import trend_filter


ScoreFunc = Literal["dirac", "exp"]
CombineMode = Literal["sum", "max"]
WeightMode = Literal["soft", "binary"]


@dataclass
class RobustTSFParams:
    # 你的业务设定
    K: int = 30
    O: int = 7

    # 作者趋势滤波主设置（你给的 trendfilter_modify 支持）
    trendfilter_loss: str = "mae"
    l_norm: int = 1
    alpha_2: float = 0.3
    solver: str = "ECOS"   # 若你环境没装 ECOS，可改 "SCS"

    # 异常分数（按作者：看窗口末端更重要）
    score_func: ScoreFunc = "dirac"
    lay_back: int = 7  # 贴合 O=7（作者默认常用 1，这里按你业务）

    # 阈值：你要求 quantile=0.9
    tau_quantile: float = 0.90

    # 三分类合并方式：宏观建议 sum
    combine_mode: CombineMode = "sum"

    # 权重模式：soft 更稳（异常窗口降权而不是直接扔）
    weight_mode: WeightMode = "soft"


def _cal_anoscore(err_1d: np.ndarray, func: ScoreFunc, start_T: int, end_T: int) -> float:
    """复刻作者的窗口末端加权（dirac/exp）。"""
    anoscore = 0.0
    if func == "exp":
        for t in range(start_T, end_T):
            anoscore += np.exp(-np.square(t - (end_T - 1))) * float(err_1d[t])
    else:  # dirac
        for t in range(start_T, end_T):
            anoscore += float(err_1d[t])
    return float(anoscore)


def _fit_trend_on_scaled(y_scaled_1d: np.ndarray, p: RobustTSFParams) -> np.ndarray:
    """对整条序列拟合一次趋势（作者就是这么用的）。"""
    T = len(y_scaled_1d)
    x = np.arange(T, dtype=float) / 10.0
    res = trend_filter(
        x=x,
        y=y_scaled_1d,
        loss=p.trendfilter_loss,
        l_norm=p.l_norm,
        alpha_2=p.alpha_2,
        solver=p.solver,
    )
    return np.asarray(res["y_fit"], dtype=float).reshape(-1)


def compute_window_scores_and_weights(
    master_filled: pd.DataFrame,
    y_cols: List[str],
    K: int = 30,
    O: int = 7,
    tau_quantile: float = 0.90,
    score_func: ScoreFunc = "dirac",
    lay_back: int = 7,
    combine_mode: CombineMode = "sum",
    weight_mode: WeightMode = "soft",
    trendfilter_loss: str = "mae",
    l_norm: int = 1,
    alpha_2: float = 0.3,
    solver: str = "ECOS",
) -> pd.DataFrame:
    """
    为了兼容你 run_teamB.py 里原来的导入名称：
      from tools.robusttsf import compute_window_scores_and_weights

    返回列：
      window_start/window_end/label_start/label_end/score/tau/weight
    """
    p = RobustTSFParams(
        K=K, O=O,
        trendfilter_loss=trendfilter_loss,
        l_norm=l_norm,
        alpha_2=alpha_2,
        solver=solver,
        score_func=score_func,
        lay_back=lay_back,
        tau_quantile=tau_quantile,
        combine_mode=combine_mode,
        weight_mode=weight_mode,
    )

    if "date" not in master_filled.columns:
        raise ValueError("master_filled 必须包含 date 列")

    df = master_filled.copy().sort_values("date").reset_index(drop=True)
    dates = pd.to_datetime(df["date"])

    T = len(df)
    if T < p.K + p.O:
        raise ValueError(f"数据长度不足：T={T}, 需要至少 K+O={p.K+p.O}")

    # 1) 对每个 y：ffill/bfill -> 标准化 -> trend_filter -> trend_scaled
    y_scaled_map: Dict[str, np.ndarray] = {}
    trend_scaled_map: Dict[str, np.ndarray] = {}

    for col in y_cols:
        y = pd.to_numeric(df[col], errors="coerce")
        y = y.ffill().bfill()
        y_np = y.to_numpy(dtype=float)

        scaler = StandardScaler()
        y_scaled = scaler.fit_transform(y_np.reshape(-1, 1)).reshape(-1)
        trend_scaled = _fit_trend_on_scaled(y_scaled, p)

        y_scaled_map[col] = y_scaled
        trend_scaled_map[col] = trend_scaled

    # 2) 切窗口算分数（只看窗口末端 lay_back 天）
    rows = []
    for end in range(p.K - 1, T - p.O):
        start = end - p.K + 1

        scores_each = []
        for col in y_cols:
            err = np.abs(
                y_scaled_map[col][start:end + 1] - trend_scaled_map[col][start:end + 1]
            )
            end_T = err.shape[0]
            start_T = max(0, end_T - p.lay_back)
            s = _cal_anoscore(err, p.score_func, start_T, end_T)
            scores_each.append(s)

        score = float(np.max(scores_each)) if p.combine_mode == "max" else float(np.sum(scores_each))

        rows.append({
            "window_start": dates.iloc[start],
            "window_end": dates.iloc[end],
            "label_start": dates.iloc[end + 1],
            "label_end": dates.iloc[end + p.O],
            "score": score,
        })

    out = pd.DataFrame(rows)

    # 3) quantile 阈值（你要 0.9）
    tau = float(out["score"].quantile(p.tau_quantile))
    out["tau"] = tau

    if p.weight_mode == "binary":
        out["weight"] = (out["score"] <= tau).astype(float)
    else:
        # soft：异常越大权重越小（更稳）
        out["weight"] = np.where(out["score"] <= tau, 1.0, np.clip(tau / (out["score"] + 1e-12), 0.0, 1.0))

    return out