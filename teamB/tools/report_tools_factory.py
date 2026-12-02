# -*- coding: utf-8 -*-
from __future__ import annotations

import json
import os
from typing import Any, Dict, Tuple, Optional

import pandas as pd


def _abs_path(run_dir: str, rel_path: str) -> str:
    rel_path = rel_path.replace("\\", "/").lstrip("/")
    return os.path.join(run_dir, rel_path)


def _df_to_markdown_fallback(df: pd.DataFrame, index: bool = False) -> str:
    """
    优先 to_markdown；缺 tabulate 时回退 to_string，保证工具永不因依赖缺失而失败。
    """
    try:
        return df.to_markdown(index=index)
    except Exception:
        return "```\n" + df.to_string(index=index) + "\n```"


def _parse_y_name(y_name: Any) -> Tuple[str, Optional[int]]:
    """
    兼容 LLM 乱写参数：
    - "y_agri=-1" -> ("y_agri", -1)  表示想取负相关 TopK
    - "y_agri=neg" / "y_agri=negative" -> ("y_agri", -1)
    - "y_agri=+1" -> ("y_agri", +1)
    - "y_agri" -> ("y_agri", None)   表示返回正+负两组
    """
    s = str(y_name).strip()
    if "=" not in s:
        return s, None
    left, right = s.split("=", 1)
    left = left.strip()
    right = right.strip().lower()
    if right in ("-1", "neg", "negative", "minus1", "minus"):
        return left, -1
    if right in ("+1", "pos", "positive", "plus1", "plus", "1"):
        return left, +1
    # 其他奇怪后缀：直接忽略后缀，按默认两组返回
    return left, None


def make_report_tools(run_dir: str):
    """
    给 Agno Agent/Team 用的工具集合（Function tools factory）。
    注意：run_dir 是本次运行的 outputs/run_xxx 目录。
    """
    from agno.tools.function import Function  # agno 内置 Function tool 包装器
    from pydantic import validate_call

    @validate_call
    def read_json(rel_path: str) -> str:
        path = _abs_path(run_dir, rel_path)
        if not os.path.exists(path):
            return f"未找到文件：{path}"
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        return json.dumps(obj, ensure_ascii=False, indent=2)

    @validate_call
    def read_csv(rel_path: str, n: int = 20) -> str:
        path = _abs_path(run_dir, rel_path)
        if not os.path.exists(path):
            return f"未找到文件：{path}"
        df = pd.read_csv(path)
        return _df_to_markdown_fallback(df.head(int(n)), index=False)

    @validate_call
    def corr_top(rel_path: str, y_name: str, topk: int = 10) -> str:
        """
        读取相关性矩阵（csv），输出 y_name 的 Top 正/负相关。
        兼容 y_name="y_agri=-1" 这种写法（取负相关 TopK）。
        """
        path = _abs_path(run_dir, rel_path)
        if not os.path.exists(path):
            return f"未找到文件：{path}"

        corr = pd.read_csv(path, index_col=0)
        # 清洗 index/columns，避免空格导致的 KeyError
        corr.index = corr.index.astype(str).str.strip()
        corr.columns = corr.columns.astype(str).str.strip()

        y_clean, mode = _parse_y_name(y_name)

        if y_clean in corr.index:
            s = corr.loc[y_clean]
        elif y_clean in corr.columns:
            s = corr[y_clean]
        else:
            # 输出可用的 y 名称，帮助定位
            candidates = [x for x in corr.index[:50].tolist()]
            return (
                f"y_name='{y_clean}' 不在相关性矩阵中。\n\n"
                f"可用行名示例（前50）：{candidates}"
            )

        s = s.dropna()
        # 去掉自身相关
        if y_clean in s.index:
            s = s.drop(index=y_clean, errors="ignore")

        k = max(1, int(topk))

        def _pack_table(ss: pd.Series, ascending: bool, title: str) -> str:
            tmp = ss.sort_values(ascending=ascending).head(k)
            df = pd.DataFrame({"feature": tmp.index.astype(str), "corr": tmp.values})
            return f"### {title}\n" + _df_to_markdown_fallback(df, index=False)

        # mode: None -> 输出正+负； +1 -> 只输出正； -1 -> 只输出负
        out = [f"## corr_top: y={y_clean} (topk={k})"]
        if mode is None:
            out.append(_pack_table(s, ascending=False, title="Top 正相关"))
            out.append(_pack_table(s, ascending=True, title="Top 负相关"))
        elif mode == +1:
            out.append(_pack_table(s, ascending=False, title="Top 正相关（仅）"))
        else:
            out.append(_pack_table(s, ascending=True, title="Top 负相关（仅）"))
        return "\n\n".join(out)

    @validate_call
    def events_stats(rel_path: str) -> str:
        """
        读取 anomaly_events.csv，输出各类事件计数 + 前若干行示例。
        """
        path = _abs_path(run_dir, rel_path)
        if not os.path.exists(path):
            return f"未找到文件：{path}"

        df = pd.read_csv(path)
        if df.empty:
            return "anomaly_events 为空。"

        # 常见字段：type / event_type / reason / start_date / end_date / n_days ...
        col_type = None
        for c in ["type", "event_type", "reason", "category"]:
            if c in df.columns:
                col_type = c
                break

        out = ["## events_stats"]
        if col_type is not None:
            g = df.groupby(col_type).size().reset_index(name="count").sort_values("count", ascending=False)
            out.append("### 各类事件数量\n" + _df_to_markdown_fallback(g, index=False))
        else:
            out.append("（未发现 type/event_type/reason 字段，无法按类别汇总）")

        out.append("### 事件示例（前50行）\n" + _df_to_markdown_fallback(df.head(50), index=False))
        return "\n\n".join(out)

    @validate_call
    def window_weight_stats(rel_path: str) -> str:
        """
        读取窗口分数与权重文件（window_scores_and_weights.csv），输出统计摘要。
        """
        path = _abs_path(run_dir, rel_path)
        if not os.path.exists(path):
            return f"未找到文件：{path}"

        df = pd.read_csv(path)
        if df.empty:
            return "window_scores_and_weights 为空。"

        # 尝试识别权重列
        weight_col = None
        for c in ["weight", "w", "sample_weight", "window_weight"]:
            if c in df.columns:
                weight_col = c
                break

        out = ["## window_weight_stats"]
        out.append(f"- windows: {len(df)}")
        if weight_col is not None:
            desc = df[weight_col].describe().to_frame(name=weight_col).reset_index().rename(columns={"index": "stat"})
            out.append("### 权重统计\n" + _df_to_markdown_fallback(desc, index=False))
        else:
            out.append("（未识别到 weight 列：weight/w/sample_weight/window_weight）")

        out.append("### 示例（前20行）\n" + _df_to_markdown_fallback(df.head(20), index=False))
        return "\n\n".join(out)

    # 注意：Function(...) 的参数名在不同 agno 版本略有差异，
    # 但你现有项目能跑起来，说明这里的签名与你版本匹配。
    tools = [
        Function(name="read_json", description="读取 JSON 文件并返回内容", entrypoint=read_json),
        Function(name="read_csv", description="读取 CSV 文件并返回前n行Markdown表格", entrypoint=read_csv),
        Function(name="corr_top", description="输出指定y的Top正/负相关", entrypoint=corr_top),
        Function(name="events_stats", description="统计异常事件并给出示例", entrypoint=events_stats),
        Function(name="window_weight_stats", description="统计窗口权重并给出示例", entrypoint=window_weight_stats),
    ]
    return tools