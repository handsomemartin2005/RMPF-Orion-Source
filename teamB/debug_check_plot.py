# -*- coding: utf-8 -*-
from __future__ import annotations

import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


def basic_checks(df: pd.DataFrame, name: str):
    out = {}
    out[f"{name}_rows"] = len(df)
    out[f"{name}_cols"] = df.shape[1]

    if "date" in df.columns:
        d = pd.to_datetime(df["date"], errors="coerce")
        out[f"{name}_date_na"] = int(d.isna().sum())
        out[f"{name}_date_unique"] = int(d.nunique(dropna=True))
        out[f"{name}_date_duplicated"] = int(d.duplicated().sum())
        out[f"{name}_date_sorted"] = bool(d.is_monotonic_increasing)
        out[f"{name}_date_min"] = str(d.min())[:10]
        out[f"{name}_date_max"] = str(d.max())[:10]
    return out


def series_checks(s: pd.Series, label: str):
    out = {}
    x = pd.to_numeric(s, errors="coerce")
    out[f"{label}_na"] = int(x.isna().sum())
    out[f"{label}_zero"] = int((x == 0).sum())
    out[f"{label}_min"] = float(np.nanmin(x.values)) if np.isfinite(np.nanmin(x.values)) else np.nan
    out[f"{label}_max"] = float(np.nanmax(x.values)) if np.isfinite(np.nanmax(x.values)) else np.nan
    out[f"{label}_mean"] = float(np.nanmean(x.values)) if np.isfinite(np.nanmean(x.values)) else np.nan
    out[f"{label}_std"] = float(np.nanstd(x.values)) if np.isfinite(np.nanstd(x.values)) else np.nan

    # 检测“交替锯齿”特征：与 (-1)^t 的相关性（|corr| 越大越像隔日交替）
    idx = np.arange(len(x))
    alt = ((-1) ** idx).astype(float)
    mask = np.isfinite(x.values)
    if mask.sum() > 20:
        corr = np.corrcoef(x.values[mask], alt[mask])[0, 1]
    else:
        corr = np.nan
    out[f"{label}_alt_corr_with_-1^t"] = float(corr) if np.isfinite(corr) else np.nan

    # 日变化幅度（如果很多非常小，可能是被“平滑/常数填充”）
    dx = np.abs(np.diff(x.values))
    out[f"{label}_median_abs_diff"] = float(np.nanmedian(dx)) if len(dx) else np.nan
    out[f"{label}_p95_abs_diff"] = float(np.nanpercentile(dx, 95)) if len(dx) else np.nan
    return out


def plot_raw_vs_filled(raw: pd.DataFrame, filled: pd.DataFrame, out_png: str):
    plt.figure(figsize=(14, 5))
    for col in ["y_resident", "y_agri", "y_proxy_industry"]:
        if col in raw.columns:
            plt.plot(pd.to_datetime(raw["date"]), raw[col], linewidth=1, label=f"{col} raw")
        if col in filled.columns:
            plt.plot(pd.to_datetime(filled["date"]), filled[col], linewidth=1, label=f"{col} filled", alpha=0.7)
    plt.title("Raw vs Filled 对比（同图叠加）")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()


def plot_proxy_zoom(filled: pd.DataFrame, out_png: str, start="2018-01-01", end="2023-12-31"):
    d = filled.copy()
    d["date"] = pd.to_datetime(d["date"])
    m = (d["date"] >= pd.to_datetime(start)) & (d["date"] <= pd.to_datetime(end))
    dz = d.loc[m].sort_values("date")
    plt.figure(figsize=(14, 4))
    plt.plot(dz["date"], dz["y_proxy_industry"], linewidth=1)
    plt.title(f"y_proxy_industry 放大区间：{start} ~ {end}")
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()


def plot_duplicate_dates(df: pd.DataFrame, out_png: str):
    d = df.copy()
    d["date"] = pd.to_datetime(d["date"])
    dup = d[d["date"].duplicated(keep=False)].sort_values("date")
    if dup.empty:
        return False
    plt.figure(figsize=(14, 4))
    plt.plot(dup["date"], pd.to_numeric(dup.get("y_proxy_industry"), errors="coerce"), marker="o", linestyle="-")
    plt.title("重复日期检查（仅绘制重复日期的 y_proxy_industry）")
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True, help="outputs/run_xxx 目录")
    args = ap.parse_args()

    run_dir = args.run_dir
    processed = os.path.join(run_dir, "processed")
    reports = os.path.join(run_dir, "reports")
    figs = os.path.join(run_dir, "figs")
    ensure_dir(reports)
    ensure_dir(figs)

    raw_path = os.path.join(processed, "y_wide.parquet")
    filled_path = os.path.join(processed, "y_wide_filled.parquet")
    events_path = os.path.join(reports, "anomaly_events.csv")

    if not os.path.exists(raw_path):
        raise FileNotFoundError(raw_path)
    if not os.path.exists(filled_path):
        raise FileNotFoundError(filled_path)

    raw = pd.read_parquet(raw_path)
    filled = pd.read_parquet(filled_path)

    summary = {}
    summary.update(basic_checks(raw, "raw"))
    summary.update(basic_checks(filled, "filled"))

    for col in ["y_resident", "y_agri", "y_proxy_industry"]:
        if col in raw.columns:
            summary.update(series_checks(raw[col], f"raw_{col}"))
        if col in filled.columns:
            summary.update(series_checks(filled[col], f"filled_{col}"))

    # 补全造成的改动量（仅在两者日期对齐后比较）
    r = raw.copy()
    f = filled.copy()
    r["date"] = pd.to_datetime(r["date"])
    f["date"] = pd.to_datetime(f["date"])
    m = pd.merge(r, f, on="date", how="inner", suffixes=("_raw", "_filled")).sort_values("date")

    for col in ["y_resident", "y_agri", "y_proxy_industry"]:
        a = pd.to_numeric(m.get(f"{col}_raw"), errors="coerce")
        b = pd.to_numeric(m.get(f"{col}_filled"), errors="coerce")
        diff = np.abs(b.values - a.values)
        summary[f"{col}_mean_abs_change_due_to_impute"] = float(np.nanmean(diff))
        summary[f"{col}_p95_abs_change_due_to_impute"] = float(np.nanpercentile(diff[np.isfinite(diff)], 95)) if np.isfinite(diff).any() else np.nan

    # 输出诊断表
    out_csv = os.path.join(reports, "debug_check_summary.csv")
    pd.DataFrame([summary]).to_csv(out_csv, index=False, encoding="utf-8-sig")

    # 图：raw vs filled
    out_png1 = os.path.join(figs, "debug_raw_vs_filled.png")
    plot_raw_vs_filled(raw, filled, out_png1)

    # 图：放大 y_proxy_industry 可疑段
    if "y_proxy_industry" in filled.columns:
        out_png2 = os.path.join(figs, "debug_proxy_zoom_2018_2023.png")
        plot_proxy_zoom(filled, out_png2)

    # 图：重复日期
    out_png3 = os.path.join(figs, "debug_duplicate_dates.png")
    has_dup = plot_duplicate_dates(filled, out_png3)

    print("=== Debug done ===")
    print("summary:", out_csv)
    print("raw_vs_filled:", out_png1)
    if os.path.exists(os.path.join(figs, "debug_proxy_zoom_2018_2023.png")):
        print("proxy_zoom:", os.path.join(figs, "debug_proxy_zoom_2018_2023.png"))
    if has_dup:
        print("duplicate_dates:", out_png3)
    else:
        print("duplicate_dates: none")


if __name__ == "__main__":
    main()