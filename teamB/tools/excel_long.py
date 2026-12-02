# -*- coding: utf-8 -*-
from __future__ import annotations
from typing import Tuple
import numpy as np
import pandas as pd


def _parse_date_any(x) -> pd.Timestamp:
    if pd.isna(x):
        return pd.NaT
    s = str(x).strip().replace(".0", "")
    if len(s) == 8 and s.isdigit():
        return pd.to_datetime(s, format="%Y%m%d", errors="coerce")
    return pd.to_datetime(s, errors="coerce")


def build_power_long_and_wide(
    df_power: pd.DataFrame,
    region_name: str,
    treat_zero_as_missing: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    blocks = []
    for suf in ["", ".1", ".2"]:
        cols = {f"地区{suf}": "region", f"日期{suf}": "date", f"分类{suf}": "category", f"日电量{suf}": "y"}
        if not all(c in df_power.columns for c in cols.keys()):
            continue
        b = df_power[list(cols.keys())].rename(columns=cols)
        b["date"] = b["date"].apply(_parse_date_any)
        b["y"] = pd.to_numeric(b["y"], errors="coerce")
        b = b.dropna(subset=["date", "category", "y"])
        b = b[b["region"].astype(str).str.contains(region_name, na=False)]
        blocks.append(b)

    if not blocks:
        raise RuntimeError("日电量表解析失败：检查列名(地区/日期/分类/日电量)及 .1/.2 后缀")

    y_long = pd.concat(blocks, ignore_index=True).copy()
    y_long["category"] = y_long["category"].astype(str).str.strip()

    # 规范类别
    cat_map = {"居民": "居民", "农业": "农业", "代理工商业": "代理工商业"}
    y_long["category"] = y_long["category"].map(lambda x: cat_map.get(x, x))

    # 去重：同日同类求和
    y_long = y_long.groupby(["date", "region", "category"], as_index=False)["y"].sum()

    y_wide = y_long.pivot_table(index="date", columns="category", values="y", aggfunc="sum").reset_index()
    rename = {}
    for c in y_wide.columns:
        if c == "date":
            continue
        if c == "居民":
            rename[c] = "y_resident"
        elif c == "农业":
            rename[c] = "y_agri"
        elif c == "代理工商业":
            rename[c] = "y_proxy_industry"
    y_wide = y_wide.rename(columns=rename)

    for col in ["y_resident", "y_agri", "y_proxy_industry"]:
        if col not in y_wide.columns:
            y_wide[col] = np.nan

    if treat_zero_as_missing:
        for col in ["y_resident", "y_agri", "y_proxy_industry"]:
            y_wide.loc[y_wide[col] == 0, col] = np.nan

    y_wide["y_total"] = y_wide[["y_resident", "y_agri", "y_proxy_industry"]].sum(axis=1, min_count=1)
    y_wide = y_wide.sort_values("date")

    qc_rows = []
    for col in ["y_resident", "y_agri", "y_proxy_industry", "y_total"]:
        s = y_wide[col]
        qc_rows.append({
            "col": col,
            "days": int(y_wide["date"].nunique()),
            "missing_rate": float(s.isna().mean()),
            "min": float(s.min(skipna=True)) if s.notna().any() else np.nan,
            "max": float(s.max(skipna=True)) if s.notna().any() else np.nan,
        })
    y_qc = pd.DataFrame(qc_rows)
    return y_long, y_wide, y_qc