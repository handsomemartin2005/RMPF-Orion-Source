# -*- coding: utf-8 -*-
# src/02_curator/teamB_jiaozuo_agno/tools/report_team_tools.py
from __future__ import annotations

import os
import json
import pandas as pd


class TeamBReportTools:
    """
    提供给 Agno Agent/Team 的工具：读取产物、做统计摘要、抽取Top相关等。
    """
    def __init__(self, run_dir: str):
        self.run_dir = run_dir

    def _p(self, rel: str) -> str:
        return os.path.join(self.run_dir, rel)

    def read_csv_head(self, rel_path: str, n: int = 10) -> str:
        path = self._p(rel_path)
        df = pd.read_csv(path)
        return df.head(n).to_markdown(index=False)

    def load_json(self, rel_path: str) -> str:
        path = self._p(rel_path)
        with open(path, "r", encoding="utf-8") as f:
            return json.dumps(json.load(f), ensure_ascii=False, indent=2)

    def corr_top_pos_neg(self, corr_csv_rel: str, y_col: str, topk: int = 8) -> str:
        path = self._p(corr_csv_rel)
        corr = pd.read_csv(path, index_col=0)
        s = corr.loc[y_col].dropna().sort_values(ascending=False)
        pos = s.head(topk)
        neg = s.tail(topk)
        out = {
            "y": y_col,
            "top_pos": {k: float(v) for k, v in pos.items()},
            "top_neg": {k: float(v) for k, v in neg.items()},
        }
        return json.dumps(out, ensure_ascii=False, indent=2)

    def events_stats(self, events_rel: str = "reports/anomaly_events.csv") -> str:
        path = self._p(events_rel)
        df = pd.read_csv(path)
        if df.empty:
            return json.dumps({"events": 0}, ensure_ascii=False, indent=2)
        g = df.groupby(["series", "type"]).size().reset_index(name="count")
        return g.to_markdown(index=False)

    def window_weight_stats(self, win_rel: str = "processed/window_scores_and_weights.csv") -> str:
        path = self._p(win_rel)
        df = pd.read_csv(path)
        if df.empty:
            return json.dumps({"windows": 0}, ensure_ascii=False, indent=2)
        total = len(df)
        down = int((df["weight"] < 1.0).sum())
        ratio = down / total if total else 0.0
        out = {
            "windows": total,
            "downweighted": down,
            "downweighted_ratio": ratio,
            "score_min": float(df["score"].min()),
            "score_p50": float(df["score"].quantile(0.5)),
            "score_p90": float(df["score"].quantile(0.9)),
            "tau": float(df["tau"].iloc[0]) if "tau" in df.columns else None,
        }
        return json.dumps(out, ensure_ascii=False, indent=2)


def build_report_template_markdown(run_dir: str) -> str:
    return f"""# TeamB（焦作市宏观）Curator 报告（模板）

运行目录：`{run_dir}`

本次未启用 LLM Team（缺少 OPENAI_API_KEY 或配置关闭），因此生成模板报告。

请查看以下产物：
- `reports/y_quality_report.csv`
- `reports/weather_quality_report.csv`
- `reports/corr_primary.csv` / `reports/corr_secondary.csv`
- `reports/anomaly_events.csv`
- `processed/window_scores_and_weights.csv`
- `figs/` 下的图

后续：配置 OPENAI_API_KEY 后，将自动由 TeamB_CuratorTeam 输出完整解释版报告。
"""