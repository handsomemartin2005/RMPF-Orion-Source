# -*- coding: utf-8 -*-
# src/02_curator/teamB_jiaozuo/tools/correlation.py
from __future__ import annotations

from typing import Dict, List
import json
import numpy as np
import pandas as pd


def run_correlation_reports(
    master: pd.DataFrame,
    y_cols: List[str],
    weak_th: float,
    method_primary: str,
    method_secondary: str,
    out_reports_dir: str,
) -> Dict[str, object]:
    df = master.copy().set_index("date")
    x_cols = [c for c in df.columns if c not in (y_cols + ["y_total"])]

    corr_primary = df[y_cols + x_cols].corr(method=method_primary).loc[y_cols, x_cols]
    corr_secondary = df[y_cols + x_cols].corr(method=method_secondary).loc[y_cols, x_cols]

    corr_primary.to_csv(f"{out_reports_dir}/corr_primary.csv", encoding="utf-8-sig")
    corr_secondary.to_csv(f"{out_reports_dir}/corr_secondary.csv", encoding="utf-8-sig")

    summary = {}
    for y in y_cols:
        s = corr_primary.loc[y].dropna().sort_values(ascending=False)
        summary[y] = {
            "top_pos": s.head(10).to_dict(),
            "top_neg": s.tail(10).to_dict(),
            "weak_features_count": int((s.abs() < weak_th).sum()),
        }

    with open(f"{out_reports_dir}/corr_top_pos_neg_weak.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    return {"corr_primary": corr_primary, "corr_secondary": corr_secondary, "summary": summary}