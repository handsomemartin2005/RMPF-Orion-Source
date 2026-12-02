# -*- coding: utf-8 -*-
from __future__ import annotations
from typing import Tuple, Optional, List
import numpy as np
import pandas as pd


def _select_best_col(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    best, best_score = None, -1e18
    for c in candidates:
        if c not in df.columns:
            continue
        x = pd.to_numeric(df[c], errors="coerce")
        non_na = x.notna().mean()
        non_zero = (x.fillna(0) != 0).mean()
        var = x.var(skipna=True)
        score = 10 * non_na + 3 * non_zero + 0.001 * (0.0 if pd.isna(var) else float(var))
        if score > best_score:
            best_score, best = score, c
    return best


def build_weather_daily_features(
    xlsx_path: str,
    city_name: str,
    sheet_city_hourly: str,
    sheet_qdl_hourly: str,
    sheet_second_daily: str,
    sheet_third_daily: str,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    qc = []

    # 1) 焦作市小时城市天气（平均值）
    wh = pd.read_excel(xlsx_path, sheet_name=sheet_city_hourly)
    wh = wh[wh["城市"].astype(str).str.contains(city_name, na=False)].copy()
    wh["ts"] = pd.to_datetime(wh["时间"], errors="coerce")
    wh = wh.dropna(subset=["ts"]).copy()
    wh["date"] = wh["ts"].dt.floor("D")

    agg = {
        "平均温": "mean", "最高温": "max", "最低温": "min",
        "相对湿度": "mean", "风速": "mean", "气压": "mean",
        "降水量": "sum", "蒸发量": "sum",
        "体感温度": "mean", "日照时长": "sum",
        "太阳总辐射": "sum", "总云量": "mean",
    }
    keep = [c for c in agg.keys() if c in wh.columns]
    whd = wh.groupby("date", as_index=False)[keep].agg({c: agg[c] for c in keep}).rename(columns={
        "平均温": "temp_mean", "最高温": "temp_max", "最低温": "temp_min",
        "相对湿度": "rh_mean", "风速": "wind_mean", "气压": "pres_mean",
        "降水量": "precip_sum", "蒸发量": "evap_sum",
        "体感温度": "feels_mean", "日照时长": "sun_sum",
        "太阳总辐射": "rad_sum", "总云量": "cloud_mean",
    })
    qc.append({"part": "city_hourly->daily", "days": int(whd["date"].nunique()), "cols": int(whd.shape[1])})

    # 2) 强对流/三期小时要素（qdl_3th）
    qdl = pd.read_excel(xlsx_path, sheet_name=sheet_qdl_hourly)
    qdl["ts"] = pd.to_datetime(qdl["time"], errors="coerce")
    qdl = qdl.dropna(subset=["ts"]).copy()
    qdl = qdl[qdl["cityname"].astype(str).str.contains(city_name, na=False)].copy()
    qdl["date"] = qdl["ts"].dt.floor("D")

    pairs = [("cp", "CP"), ("kx", "KX"), ("skt", "SKT"), ("stl2", "STL2"), ("swvl2", "SWVL2"), ("totalx", "TOTALX")]
    chosen = {}
    for lo, up in pairs:
        best = _select_best_col(qdl, [lo, up])
        if best:
            chosen[lo] = best

    use_cols = ["date"] + sorted(set(chosen.values()))
    qdl2 = qdl[use_cols].copy().rename(columns={v: k for k, v in chosen.items()})

    agg2 = {}
    for c in qdl2.columns:
        if c == "date":
            continue
        agg2[c] = "sum" if c in ["cp"] else "mean"
    qdld = qdl2.groupby("date", as_index=False).agg(agg2)
    qdld = qdld.add_prefix("qdl_").rename(columns={"qdl_date": "date"})
    qc.append({"part": "qdl_hourly->daily", "days": int(qdld["date"].nunique()), "cols": int(qdld.shape[1])})

    # 3) 二阶指标（日）
    sec = pd.read_excel(xlsx_path, sheet_name=sheet_second_daily)
    sec["date"] = pd.to_datetime(sec["时间"], errors="coerce")
    sec = sec.dropna(subset=["date"]).copy()
    sec = sec[sec["区县"].astype(str).str.contains(city_name, na=False)].copy()

    spi_best = _select_best_col(sec, ["标准化降水指数（SPI）", "SPI", "标准降水指数（SPI）"])
    cols_keep = ["date", "温湿复合指数（THI）", "干热风指数（HDWI）", "水分亏缺指数（WDI）", "温度状态指数（TCI）"]
    cols_keep = [c for c in cols_keep if c in sec.columns]
    if spi_best:
        cols_keep.append(spi_best)

    sec2 = sec[cols_keep].copy().rename(columns={
        "温湿复合指数（THI）": "thi",
        "干热风指数（HDWI）": "hdwi",
        "水分亏缺指数（WDI）": "wdi",
        "温度状态指数（TCI）": "tci",
        spi_best: "spi",
    })
    qc.append({"part": "second_daily", "days": int(sec2["date"].nunique()), "cols": int(sec2.shape[1])})

    # 4) 三期指标（日）
    thr = pd.read_excel(xlsx_path, sheet_name=sheet_third_daily)
    thr["date"] = pd.to_datetime(thr["日期"], errors="coerce")
    thr = thr.dropna(subset=["date"]).copy()
    thr = thr[thr["位置"].astype(str).str.contains(city_name, na=False)].copy()

    keep3 = [c for c in ["date", "TGDD_W", "TGDD_S", "MCI", "RAW7", "SPEI30"] if c in thr.columns]
    thr2 = thr[keep3].copy()
    qc.append({"part": "third_daily", "days": int(thr2["date"].nunique()), "cols": int(thr2.shape[1])})

    weather_daily = whd.merge(qdld, on="date", how="outer") \
                       .merge(sec2, on="date", how="outer") \
                       .merge(thr2, on="date", how="outer") \
                       .sort_values("date")

    qc.append({
        "part": "weather_daily_merged",
        "days": int(weather_daily["date"].nunique()),
        "cols": int(weather_daily.shape[1]),
        "missing_rate_mean": float(weather_daily.drop(columns=["date"]).isna().mean().mean()),
    })

    return weather_daily, pd.DataFrame(qc)