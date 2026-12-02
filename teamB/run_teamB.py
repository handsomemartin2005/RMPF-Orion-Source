'''
$env:PYTHONPATH="E:/pycharm/Agno_prediction;E:/pycharm/Agno_prediction/src"; python teamB/run_teamB.py
'''
# -*- coding: utf-8 -*-
from __future__ import annotations

import os
import json
from datetime import datetime
from typing import Dict, Any, List, Callable, Tuple, Optional

import pandas as pd
import yaml

from agno.db.sqlite import SqliteDb
from agno.workflow.step import Step, StepInput, StepOutput
from agno.workflow.workflow import Workflow

from agno.agent import Agent
from agno.team import Team
from agno.models.openai import OpenAIResponses

from tools.logger import setup_logger
from tools.io_excel import read_sheet
from tools.excel_long import build_power_long_and_wide
from tools.weather_daily import build_weather_daily_features
from tools.correlation import run_correlation_reports
from tools.diagnose_impute import diagnose_and_impute_power
from tools.robusttsf import compute_window_scores_and_weights
from tools.visualization import plot_power_series, plot_corr_heatmap, plot_window_score
from tools.report_team_tools import TeamBReportTools
from tools.report_team_tools import build_report_template_markdown
from tools.report_tools_factory import make_report_tools


def load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def make_run_dirs(out_root: str, run_name: str) -> Dict[str, str]:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(out_root, f"run_{run_name}_{ts}")
    dirs = {
        "run": run_dir,
        "processed": os.path.join(run_dir, "processed"),
        "reports": os.path.join(run_dir, "reports"),
        "figs": os.path.join(run_dir, "figs"),
        "cache": os.path.join(run_dir, "cache"),
    }
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)
    return dirs


# ------------------------------------------------------------
# ✅ 工具调用 Trace（强健版：扫描并批量 patch）
# ------------------------------------------------------------
def patch_agno_tool_execute_for_trace(logger=None):
    """
    更强健：扫描 agno.tools.function 模块内所有 class，
    只要存在 execute/run/__call__ 任一可调用方法，就打补丁记录 trace。
    返回 (trace, restore_fn)
    """
    import importlib

    trace: List[Dict[str, Any]] = []
    patches: List[Tuple[type, str, Callable]] = []

    def _safe_json(obj: Any, max_len: int = 800) -> Any:
        try:
            s = json.dumps(obj, ensure_ascii=False, default=str)
            if len(s) > max_len:
                s = s[:max_len] + "…(truncated)"
            return json.loads(s)
        except Exception:
            s = str(obj)
            return (s[:max_len] + "…(truncated)") if len(s) > max_len else s

    try:
        mod = importlib.import_module("agno.tools.function")
    except Exception as e:
        if logger:
            logger.warning("Could not import agno.tools.function; tool trace disabled: %s", e)
        return trace, (lambda: None)

    def wrap(cls: type, method_name: str, orig: Callable):
        def wrapped(self, *args, **kwargs):  # noqa: ANN001
            ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            rec: Dict[str, Any] = {
                "ts": ts,
                "cls": getattr(cls, "__name__", str(cls)),
                "method": method_name,
                "tool": getattr(self, "name", getattr(self, "__class__", type(self)).__name__),
                "args": _safe_json(args),
                "kwargs": _safe_json(kwargs),
                "ok": True,
                "error": None,
            }
            try:
                return orig(self, *args, **kwargs)
            except Exception as e:
                rec["ok"] = False
                rec["error"] = f"{type(e).__name__}: {e}"
                raise
            finally:
                trace.append(rec)
                if logger:
                    logger.info("[TRACE][tool_call] %s.%s tool=%s ok=%s",
                                rec["cls"], rec["method"], rec["tool"], rec["ok"])
        return wrapped

    # 扫描模块内所有 class，把 execute/run/__call__ 都 patch
    patched_any = False
    for name in dir(mod):
        obj = getattr(mod, name, None)
        if not isinstance(obj, type):
            continue
        for mn in ("execute", "run", "__call__"):
            orig = getattr(obj, mn, None)
            if callable(orig):
                try:
                    setattr(obj, mn, wrap(obj, mn, orig))
                    patches.append((obj, mn, orig))
                    patched_any = True
                    if logger:
                        logger.info("[TRACE] patch tool executor: %s.%s", obj.__name__, mn)
                except Exception:
                    pass

    if logger and not patched_any:
        logger.warning("Tool trace enabled but no patch points found in agno.tools.function")

    def restore():
        for cls, mn, orig in patches:
            try:
                setattr(cls, mn, orig)
            except Exception:
                pass

    return trace, restore


def render_tool_trace_markdown(trace: List[Dict[str, Any]], max_rows: int = 80) -> str:
    """
    不依赖 tabulate 的 markdown 表格渲染。
    """
    if not trace:
        return "（未捕获到工具调用记录：可能模型未触发工具调用，或工具执行入口不在当前 patch 范围。）"

    rows = trace[:max_rows]
    headers = ["序号", "时间", "类", "方法", "工具名", "成功", "错误(若有)"]
    md = []
    md.append("| " + " | ".join(headers) + " |")
    md.append("|" + "|".join(["---"] * len(headers)) + "|")
    for i, r in enumerate(rows, start=1):
        ts = str(r.get("ts", ""))
        cls = str(r.get("cls", ""))
        method = str(r.get("method", ""))
        tool = str(r.get("tool", ""))
        ok = "✅" if bool(r.get("ok", False)) else "❌"
        err = str(r.get("error", "") or "")
        tool = tool.replace("|", "\\|")
        err = err.replace("|", "\\|")
        md.append(f"| {i} | {ts} | {cls} | {method} | {tool} | {ok} | {err} |")

    if len(trace) > max_rows:
        md.append(f"\n> 仅展示前 {max_rows} 条，共 {len(trace)} 条。完整记录见 reports/tool_calls_trace.json")
    return "\n".join(md)


# ------------------------------------------------------------
# ✅ LLM API 调用 Trace（证明是否真的请求了 OpenAIResponses）
# ------------------------------------------------------------
def patch_openairesponses_for_trace(logger=None):
    """
    记录 OpenAIResponses 的调用次数/耗时/异常。
    返回 (llm_trace, restore_fn)
    """
    import time

    llm_trace: List[Dict[str, Any]] = []
    patches: List[Tuple[type, str, Callable]] = []

    try:
        cls = OpenAIResponses
    except Exception as e:
        if logger:
            logger.warning("Could not import OpenAIResponses; llm trace disabled: %s", e)
        return llm_trace, (lambda: None)

    cand_methods = ["run", "__call__", "response", "complete", "invoke", "generate"]

    def wrap(method_name: str, orig: Callable):
        def wrapped(self, *args, **kwargs):  # noqa: ANN001
            t0 = time.time()
            ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            rec: Dict[str, Any] = {
                "ts": ts,
                "model_id": getattr(self, "id", None),
                "method": method_name,
                "ok": True,
                "error": None,
                "elapsed_s": None,
            }
            try:
                out = orig(self, *args, **kwargs)
                return out
            except Exception as e:
                rec["ok"] = False
                rec["error"] = f"{type(e).__name__}: {e}"
                raise
            finally:
                rec["elapsed_s"] = round(time.time() - t0, 3)
                llm_trace.append(rec)
                if logger:
                    logger.info("[TRACE][llm_call] method=%s ok=%s elapsed_s=%s",
                                method_name, rec["ok"], rec["elapsed_s"])
        return wrapped

    patched_any = False
    for mn in cand_methods:
        orig = getattr(cls, mn, None)
        if callable(orig):
            try:
                setattr(cls, mn, wrap(mn, orig))
                patches.append((cls, mn, orig))
                patched_any = True
                if logger:
                    logger.info("[TRACE] patch LLM executor: OpenAIResponses.%s", mn)
            except Exception:
                pass

    if logger and not patched_any:
        logger.warning("LLM trace enabled but no patch points found on OpenAIResponses")

    def restore():
        for cls_, mn, orig in patches:
            try:
                setattr(cls_, mn, orig)
            except Exception:
                pass

    return llm_trace, restore


# ------------------------------------------------------------
# Workflow steps（确定性数据加工）
# ------------------------------------------------------------
def s01_power(step_input: StepInput) -> StepOutput:
    cfg = step_input.additional_data["cfg"]
    run_dirs = step_input.additional_data["run_dirs"]
    logger = step_input.additional_data["logger"]

    df_power = read_sheet(cfg["input"]["xlsx_path"], cfg["input"]["sheet_power_daily"])
    y_long, y_wide, y_qc = build_power_long_and_wide(
        df_power=df_power,
        region_name=cfg["input"]["region_power_name"],
        treat_zero_as_missing=cfg["pipeline"]["impute"]["treat_zero_as_missing"],
    )

    y_long.to_parquet(os.path.join(run_dirs["processed"], "y_long.parquet"), index=False)
    y_wide.to_parquet(os.path.join(run_dirs["processed"], "y_wide.parquet"), index=False)
    y_qc.to_csv(os.path.join(run_dirs["reports"], "y_quality_report.csv"), index=False, encoding="utf-8-sig")

    logger.info("[01] power done: long=%d days=%d", len(y_long), len(y_wide))
    return StepOutput(content="power ok")


def s02_weather(step_input: StepInput) -> StepOutput:
    cfg = step_input.additional_data["cfg"]
    run_dirs = step_input.additional_data["run_dirs"]
    logger = step_input.additional_data["logger"]
    s = cfg["input"]["sheets_weather"]

    weather_daily, weather_qc = build_weather_daily_features(
        xlsx_path=cfg["input"]["xlsx_path"],
        city_name=cfg["input"]["city_weather_name"],
        sheet_city_hourly=s["city_hourly"],
        sheet_qdl_hourly=s["qdl_hourly"],
        sheet_second_daily=s["second_daily"],
        sheet_third_daily=s["third_daily"],
    )
    weather_daily.to_parquet(os.path.join(run_dirs["processed"], "weather_daily.parquet"), index=False)
    weather_qc.to_csv(os.path.join(run_dirs["reports"], "weather_quality_report.csv"), index=False, encoding="utf-8-sig")

    logger.info("[02] weather done: days=%d cols=%d", len(weather_daily), weather_daily.shape[1])
    return StepOutput(content="weather ok")


def s03_master_raw(step_input: StepInput) -> StepOutput:
    run_dirs = step_input.additional_data["run_dirs"]
    logger = step_input.additional_data["logger"]

    y_wide = pd.read_parquet(os.path.join(run_dirs["processed"], "y_wide.parquet"))
    weather_daily = pd.read_parquet(os.path.join(run_dirs["processed"], "weather_daily.parquet"))

    master_raw = pd.merge(y_wide, weather_daily, on="date", how="left").sort_values("date")
    master_raw.to_parquet(os.path.join(run_dirs["processed"], "master_daily_raw.parquet"), index=False)
    logger.info("[03] master_raw merged: days=%d cols=%d", len(master_raw), master_raw.shape[1])
    return StepOutput(content="master_raw ok")


def s04_corr(step_input: StepInput) -> StepOutput:
    cfg = step_input.additional_data["cfg"]
    run_dirs = step_input.additional_data["run_dirs"]
    logger = step_input.additional_data["logger"]

    master_raw = pd.read_parquet(os.path.join(run_dirs["processed"], "master_daily_raw.parquet"))
    pack = run_correlation_reports(
        master=master_raw,
        y_cols=["y_resident", "y_agri", "y_proxy_industry"],
        weak_th=float(cfg["pipeline"]["correlation"]["weak_corr_th"]),
        method_primary=cfg["pipeline"]["correlation"]["method_primary"],
        method_secondary=cfg["pipeline"]["correlation"]["method_secondary"],
        out_reports_dir=run_dirs["reports"],
    )

    if cfg["outputs"]["save_figs"]:
        plot_corr_heatmap(pack["corr_primary"], os.path.join(run_dirs["figs"], "corr_heatmap_primary.png"), "相关性热力图（Primary）")

    logger.info("[04] corr done.")
    return StepOutput(content="corr ok")


def s05_impute(step_input: StepInput) -> StepOutput:
    cfg = step_input.additional_data["cfg"]
    run_dirs = step_input.additional_data["run_dirs"]
    logger = step_input.additional_data["logger"]

    y_wide = pd.read_parquet(os.path.join(run_dirs["processed"], "y_wide.parquet"))

    if cfg["pipeline"]["impute"]["enable"]:
        y_filled, events = diagnose_and_impute_power(
            y_wide=y_wide,
            max_gap_days=int(cfg["pipeline"]["impute"].get("max_gap_days", 7)),
            trend_window=int(cfg["pipeline"]["impute"]["trend_window"]),
            spike_mad_k=float(cfg["pipeline"]["impute"]["spike_mad_k"]),
            winsor_mad_c=float(cfg["pipeline"]["impute"]["winsor_mad_c"]),
            min_missing_segment_len=int(cfg["pipeline"]["impute"]["min_missing_segment_len"]),
            treat_zero_as_missing=bool(cfg["pipeline"]["impute"]["treat_zero_as_missing"]),
        )
    else:
        y_filled, events = y_wide.copy(), pd.DataFrame([])

    y_filled.to_parquet(os.path.join(run_dirs["processed"], "y_wide_filled.parquet"), index=False)
    events.to_csv(os.path.join(run_dirs["reports"], "anomaly_events.csv"), index=False, encoding="utf-8-sig")

    if cfg["outputs"]["save_figs"]:
        plot_power_series(y_filled, os.path.join(run_dirs["figs"], "power_3cats_filled.png"), "焦作市三分类日电量（补全后）")

    logger.info("[05] impute done. events=%d", len(events))
    return StepOutput(content="impute ok")


def s06_master_filled(step_input: StepInput) -> StepOutput:
    run_dirs = step_input.additional_data["run_dirs"]
    logger = step_input.additional_data["logger"]

    y_filled = pd.read_parquet(os.path.join(run_dirs["processed"], "y_wide_filled.parquet"))
    weather_daily = pd.read_parquet(os.path.join(run_dirs["processed"], "weather_daily.parquet"))

    master_filled = pd.merge(y_filled, weather_daily, on="date", how="left").sort_values("date")
    master_filled.to_parquet(os.path.join(run_dirs["processed"], "master_daily_filled.parquet"), index=False)

    logger.info("[06] master_filled merged: days=%d cols=%d", len(master_filled), master_filled.shape[1])
    return StepOutput(content="master_filled ok")


def s07_robust(step_input: StepInput) -> StepOutput:
    cfg = step_input.additional_data["cfg"]
    run_dirs = step_input.additional_data["run_dirs"]
    logger = step_input.additional_data["logger"]

    master_filled = pd.read_parquet(os.path.join(run_dirs["processed"], "master_daily_filled.parquet"))
    K = int(cfg["pipeline"]["window"]["K"])
    O = int(cfg["pipeline"]["window"]["O"])
    tq = float(cfg["pipeline"]["window"]["tau_quantile"])

    win_df = compute_window_scores_and_weights(
        master_filled=master_filled,
        y_cols=["y_resident", "y_agri", "y_proxy_industry"],
        K=K,
        O=O,
        tau_quantile=tq,
    )
    win_df.to_csv(os.path.join(run_dirs["processed"], "window_scores_and_weights.csv"), index=False, encoding="utf-8-sig")

    if cfg["outputs"]["save_figs"]:
        plot_window_score(win_df, os.path.join(run_dirs["figs"], "window_score_timeline.png"),
                          f"RobustTSF窗口异常分数时间线（K={K},O={O},tau_q={tq}）")

    logger.info("[07] robust windows done. windows=%d", len(win_df))
    return StepOutput(content="robust ok")


def s08_summary(step_input: StepInput) -> StepOutput:
    cfg = step_input.additional_data["cfg"]
    run_dirs = step_input.additional_data["run_dirs"]
    logger = step_input.additional_data["logger"]

    master_filled = pd.read_parquet(os.path.join(run_dirs["processed"], "master_daily_filled.parquet"))
    summary = {
        "run_dir": os.path.abspath(run_dirs["run"]),
        "date_min": str(master_filled["date"].min())[:10] if not master_filled.empty else None,
        "date_max": str(master_filled["date"].max())[:10] if not master_filled.empty else None,
        "K": int(cfg["pipeline"]["window"]["K"]),
        "O": int(cfg["pipeline"]["window"]["O"]),
        "outputs": {
            "corr_primary": "reports/corr_primary.csv",
            "corr_secondary": "reports/corr_secondary.csv",
            "events": "reports/anomaly_events.csv",
            "win": "processed/window_scores_and_weights.csv",
        },
    }
    with open(os.path.join(run_dirs["reports"], "run_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    logger.info("[08] summary done.")
    return StepOutput(content="summary ok")

def s09_visuals(step_input: StepInput) -> StepOutput:
    cfg = step_input.additional_data["cfg"]
    run_dirs = step_input.additional_data["run_dirs"]
    logger = step_input.additional_data["logger"]

    from tools.visualization import (
        plot_missing_heatmap, plot_gap_len_hist, plot_month_box,
        plot_corr_topbar, plot_driver_scatter_binned,
        plot_anomaly_timeline, plot_weight_hist, plot_weight_timeline
    )

    master = pd.read_parquet(os.path.join(run_dirs["processed"], "master_daily_filled.parquet"))
    y_raw = pd.read_parquet(os.path.join(run_dirs["processed"], "y_wide.parquet"))
    y_filled = pd.read_parquet(os.path.join(run_dirs["processed"], "y_wide_filled.parquet"))
    corr = pd.read_csv(os.path.join(run_dirs["reports"], "corr_primary.csv"), index_col=0)
    events = pd.read_csv(os.path.join(run_dirs["reports"], "anomaly_events.csv"))
    win = pd.read_csv(os.path.join(run_dirs["processed"], "window_scores_and_weights.csv"))

    # 1) 缺失热力图（变量太多只画前40列）
    plot_missing_heatmap(master, os.path.join(run_dirs["figs"], "qc_missing_heatmap.png"), max_cols=40)

    # 2) proxy 缺失段长度分布
    plot_gap_len_hist(
        y_raw, "y_proxy_industry",
        os.path.join(run_dirs["figs"], "qc_gaplen_y_proxy.png"),
        treat_zero_as_missing=cfg["pipeline"]["impute"]["treat_zero_as_missing"]
    )

    # 3) 异常事件时间线（proxy）
    plot_anomaly_timeline(events, os.path.join(run_dirs["figs"], "qc_events_timeline_proxy.png"), series="y_proxy_industry")

    # 4) 月份箱线图（三类y）
    for c in ["y_resident", "y_agri", "y_proxy_industry"]:
        plot_month_box(y_filled, c, os.path.join(run_dirs["figs"], f"season_box_month_{c}.png"))

    # 5) Top相关条形图（三类y）
    for y in ["y_resident", "y_agri", "y_proxy_industry"]:
        plot_corr_topbar(corr, y, os.path.join(run_dirs["figs"], f"corr_topbar_{y}.png"), topk=10)

    # 6) 驱动散点：挑几个最常用的气象变量（存在才画）
    driver_pairs = [
        ("y_resident", "temp_mean"),
        ("y_resident", "temp_min"),
        ("y_resident", "rh_mean"),
        ("y_agri", "temp_mean"),
        ("y_proxy_industry", "temp_mean"),
    ]
    for y_col, x_col in driver_pairs:
        if y_col in master.columns and x_col in master.columns:
            plot_driver_scatter_binned(
                master, y_col=y_col, x_col=x_col,
                fig_path=os.path.join(run_dirs["figs"], f"driver_{x_col}_vs_{y_col}.png"),
                n_bins=20
            )

    # 7) 权重图
    plot_weight_hist(win, os.path.join(run_dirs["figs"], "robust_weight_hist.png"))
    plot_weight_timeline(win, os.path.join(run_dirs["figs"], "robust_weight_timeline.png"))

    logger.info("[09] extra visuals done.")
    return StepOutput(content="visuals ok")

# ------------------------------------------------------------
# ✅ Team（多智能体）用于解释与报告
# ------------------------------------------------------------
def build_team(cfg, run_dirs):
    model_id = cfg["report"]["model_id"]
    tools = make_report_tools(run_dirs["run"])

    corr_agent = Agent(
        name="CorrAgent",
        model=OpenAIResponses(id=model_id),
        tools=tools,
        instructions=[
            "你必须先调用工具读取真实数据再写结论：",
            "1) 用 corr_top('reports/corr_primary.csv', y_name=...) 拿到三分类y的top正/负相关；",
            "2) 输出每个分类各5条正相关与5条负相关，并解释“相关≠因果”。",
            "禁止编造任何数值。"
        ],
        markdown=True,
    )

    anomaly_agent = Agent(
        name="AnomalyAgent",
        model=OpenAIResponses(id=model_id),
        tools=tools,
        instructions=[
            "你必须先调用工具 events_stats('reports/anomaly_events.csv') 统计异常事件，再写总结。",
            "按 Missing_or_Zero / Gaussian_Spike / Constant_Shift_Suspected 三类分别总结：数量、典型时间段、处置建议。",
            "禁止编造任何数量与日期。"
        ],
        markdown=True,
    )

    robust_agent = Agent(
        name="RobustTSFAgent",
        model=OpenAIResponses(id=model_id),
        tools=tools,
        instructions=[
            "你必须先调用 window_weight_stats('processed/window_scores_and_weights.csv') 读取窗口统计，再写总结。",
            "解释：K=30、O=7、tau为0.9分位、weight如何用于训练（降权而非删除）。",
            "禁止编造任何数量与比例。"
        ],
        markdown=True,
    )

    team = Team(
        name="TeamB_CuratorTeam",
        model=OpenAIResponses(id=model_id),
        members=[corr_agent, anomaly_agent, robust_agent],
        instructions=(
            "你是TeamB总编。你必须先让成员通过工具读到真实文件，再整合成最终报告。\n"
            "报告结构固定：\n"
            "1) 数据概况（来自 reports/run_summary.json、y_quality_report、weather_quality_report）\n"
            "2) 相关性摘要（每类y：正/负各5条，来源 corr_primary）\n"
            "3) 缺失与异常（来源 anomaly_events 统计）\n"
            "4) RobustTSF窗口权重（来源 window_weight_stats）\n"
            "5) 给Team4训练的接口说明（如何使用 weight）\n"
            "每一节都要引用工具返回的数字/字段名，禁止编造。\n"
            "最后必须新增一节【Agno调用可视化】（由外部注入），用于证明你确实调用了工具/模型。"
        ),
        show_members_responses=True,
        markdown=True,
    )
    return team


def run_team_report(cfg: dict, run_dirs: dict, logger) -> None:
    report_path = os.path.join(run_dirs["reports"], "teamB_report.md")

    use_llm = bool(cfg.get("report", {}).get("use_llm_agent", True))
    has_key = bool(os.getenv("OPENAI_API_KEY", "").strip())

    if use_llm and has_key:
        # ✅ 开启 trace：工具 + LLM
        tool_trace, restore_tool = patch_agno_tool_execute_for_trace(logger=logger)
        llm_trace, restore_llm = patch_openairesponses_for_trace(logger=logger)

        prompt = f"""
你们正在为 TeamB（焦作市宏观）生成 Curator 报告。
运行目录：{os.path.abspath(run_dirs["run"])}

硬性要求：
- 必须先调用工具读取：
  1) read_json('reports/run_summary.json')
  2) read_csv('reports/y_quality_report.csv', n=20)
  3) read_csv('reports/weather_quality_report.csv', n=20)
  4) corr_top('reports/corr_primary.csv', y_name='y_resident'/'y_agri'/'y_proxy_industry', topk=10)
  5) events_stats('reports/anomaly_events.csv')
  6) window_weight_stats('processed/window_scores_and_weights.csv')
- 报告中所有数字必须来自工具输出。
- 禁止出现“无法访问文件/请你提供数据/泛泛而谈”等内容。

请输出最终 markdown 报告。
"""

        try:
            # ✅ 先跑 ToolProbe：强制触发工具调用
            tools = make_report_tools(run_dirs["run"])
            probe = Agent(
                name="ToolProbeAgent",
                model=OpenAIResponses(id=cfg["report"]["model_id"]),
                tools=tools,
                instructions=[
                    "你必须依次调用这些工具（每个至少一次），并把工具输出原样返回（不要总结）：",
                    "1) read_json('reports/run_summary.json')",
                    "2) read_csv('reports/y_quality_report.csv', n=5)",
                    "3) corr_top('reports/corr_primary.csv', y_name='y_resident', topk=3)",
                    "4) events_stats('reports/anomaly_events.csv')",
                    "5) window_weight_stats('processed/window_scores_and_weights.csv')",
                    "输出格式：用 markdown 分段，每段标题写你调用的工具名。"
                ],
                markdown=True,
            )
            probe_out = probe.run("执行工具探针。")
            probe_text = probe_out.content if hasattr(probe_out, "content") else str(probe_out)

            probe_path = os.path.join(run_dirs["reports"], "tool_probe.md")
            with open(probe_path, "w", encoding="utf-8") as f:
                f.write(probe_text)

            # ✅ 再跑 team 正式报告
            team = build_team(cfg, run_dirs)
            out = team.run(prompt)
            content = out.content if hasattr(out, "content") else str(out)

        finally:
            restore_tool()
            restore_llm()

        # ✅ 落盘 trace
        tool_trace_path = os.path.join(run_dirs["reports"], "tool_calls_trace.json")
        with open(tool_trace_path, "w", encoding="utf-8") as f:
            json.dump(tool_trace, f, ensure_ascii=False, indent=2)

        llm_trace_path = os.path.join(run_dirs["reports"], "llm_calls_trace.json")
        with open(llm_trace_path, "w", encoding="utf-8") as f:
            json.dump(llm_trace, f, ensure_ascii=False, indent=2)

        # ✅ 报告追加可视化
        md_tool_trace = render_tool_trace_markdown(tool_trace, max_rows=80)

        llm_n = len(llm_trace)
        llm_ok = sum(1 for x in llm_trace if x.get("ok"))
        llm_fail = llm_n - llm_ok
        llm_elapsed = sum(float(x.get("elapsed_s") or 0) for x in llm_trace)

        warn = ""
        if len(tool_trace) == 0:
            warn = (
                "\n\n⚠️ **警告：本次未捕获到任何工具调用（tool trace = 0）**。"
                "这意味着模型可能没有真正读取CSV/JSON而是直接生成文本。\n"
                "建议：1) 打开 reports/tool_probe.md 看看是否真的返回了工具输出；"
                "2) 检查你用的模型是否支持 tool calling；"
                "3) 若 tool_probe 也没触发工具调用，说明工具执行入口不在 agno.tools.function，需要进一步扩大 patch 范围。\n"
            )

        md_footer = f"""

---

## Agno调用可视化

### 1) LLM API 调用（证明是否真的调用了模型）
- trace文件：`reports/llm_calls_trace.json`
- 调用次数：{llm_n}（成功 {llm_ok} / 失败 {llm_fail}）
- 总耗时（累计）：{round(llm_elapsed, 3)} s

### 2) 工具调用（证明是否真的读取了本地数据）
- trace文件：`reports/tool_calls_trace.json`
- 工具探针输出：`reports/tool_probe.md`
- 捕获条数：{len(tool_trace)}{warn}

{md_tool_trace}
"""

        with open(report_path, "w", encoding="utf-8") as f:
            f.write(content + md_footer)

        logger.info("[09] team report done: %s", report_path)
        logger.info("[09] tool trace saved: %s (n=%d)", tool_trace_path, len(tool_trace))
        logger.info("[09] llm trace saved: %s (n=%d)", llm_trace_path, len(llm_trace))
        logger.info("[09] tool probe saved: %s", os.path.join(run_dirs["reports"], "tool_probe.md"))
        return

    # 无 key / 不启用 LLM：模板报告
    md = build_report_template_markdown(run_dirs["run"])
    md += """

---

## Agno调用可视化

当前为 **模板模式**（report.use_llm_agent=false 或缺少 OPENAI_API_KEY），未调用 Agno Team/Agent。
如需启用：请设置 `OPENAI_API_KEY` 并开启 `report.use_llm_agent: true`。
"""
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(md)
    logger.info("[09] template report done: %s", report_path)


def main():
    cfg_path = os.path.join(os.path.dirname(__file__), "teamB.yaml")
    cfg = load_yaml(cfg_path)

    logger = setup_logger(cfg["run"]["log_file"])
    logger.info("=== TeamB start === cfg=%s", cfg_path)

    run_dirs = make_run_dirs(cfg["run"]["out_root"], cfg["run"]["name"])
    logger.info("Run dir: %s", os.path.abspath(run_dirs["run"]))

    db = SqliteDb(db_file=cfg["run"]["workflow_db"])

    wf = Workflow(
        name="TeamB Jiaozuo Workflow",
        description="确定性数据加工 + 多智能体解释报告",
        db=db,
        steps=[
            Step(name="01_power", executor=s01_power),
            Step(name="02_weather", executor=s02_weather),
            Step(name="03_master_raw", executor=s03_master_raw),
            Step(name="04_corr", executor=s04_corr),
            Step(name="05_impute", executor=s05_impute),
            Step(name="06_master_filled", executor=s06_master_filled),
            Step(name="07_robust", executor=s07_robust),
            Step(name="08_summary", executor=s08_summary),
            Step(name="09_visuals", executor=s09_visuals),
        ],
    )

    wf.run(
        input="run_teamB_jiaozuo",
        additional_data={"cfg": cfg, "run_dirs": run_dirs, "logger": logger},
        markdown=True,
    )

    # ✅ 最后一步：多智能体 Team 出报告（并附带模型/工具调用可视化）
    run_team_report(cfg, run_dirs, logger)

    logger.info("=== TeamB done ===")
    print("TeamB finished. Run dir:", os.path.abspath(run_dirs["run"]))


if __name__ == "__main__":
    main()