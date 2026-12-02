# -*- coding: utf-8 -*-
from __future__ import annotations
r'''
农业
只想让 rolling 拟合更早下行
python .\teamC_aurora\predict_teamC_aurora.py --processed_dir "E:\pycharm\Agno_prediction\teamB\outputs\run_teamB_jiaozuo_20260228_184032\processed" --cloud_img_dir "E:\pycharm\Agno_prediction\dataset\cloud_img" --window_text_csv "E:\pycharm\Agno_prediction\teamD\outputs\aurora_inputs\text_desc\window_text.csv" --y_agri --seq_len 7 --fit_stride 1 --fit_points 0

未来预测点也想更保守地下探
python .\teamC_aurora\predict_teamC_aurora.py --processed_dir "E:\pycharm\Agno_prediction\teamB\outputs\run_teamB_jiaozuo_20260228_184032\processed" --cloud_img_dir "E:\pycharm\Agno_prediction\dataset\cloud_img" --window_text_csv "E:\pycharm\Agno_prediction\teamD\outputs\aurora_inputs\text_desc\window_text.csv" --y_agri --seq_len 7 --fit_stride 1 --fit_points 0 --fit_quantile 0.35 --forecast_quantile 0.40



居民
python .\teamC_aurora\predict_teamC_aurora.py --processed_dir "E:\pycharm\Agno_prediction\teamB\outputs\run_teamB_jiaozuo_20260228_184032\processed" --cloud_img_dir "E:\pycharm\Agno_prediction\dataset\cloud_img" --window_text_csv "E:\pycharm\Agno_prediction\teamD\outputs\aurora_inputs\text_desc\window_text.csv" --y_resident

python .\teamC_aurora\predict_teamC_aurora.py --processed_dir "E:\pycharm\Agno_prediction\teamB\outputs\run_teamB_jiaozuo_20260228_184032\processed" --cloud_img_dir "E:\pycharm\Agno_prediction\dataset\cloud_img" --window_text_csv "E:\pycharm\Agno_prediction\teamD\outputs\aurora_inputs\text_desc\window_text.csv" --y_resident --seq_len 14 --fit_stride 1 --fit_points 0


工商业
python .\teamC_aurora\predict_teamC_aurora.py --processed_dir "E:\pycharm\Agno_prediction\teamB\outputs\run_teamB_jiaozuo_20260228_184032\processed" --cloud_img_dir "E:\pycharm\Agno_prediction\dataset\cloud_img" --window_text_csv "E:\pycharm\Agno_prediction\teamD\outputs\aurora_inputs\text_desc\window_text.csv" --y_proxy_industry

python .\teamC_aurora\predict_teamC_aurora.py --processed_dir "E:\pycharm\Agno_prediction\teamB\outputs\run_teamB_jiaozuo_20260228_184032\processed" --cloud_img_dir "E:\pycharm\Agno_prediction\dataset\cloud_img" --window_text_csv "E:\pycharm\Agno_prediction\teamD\outputs\aurora_inputs\text_desc\window_text.csv" --y_proxy_industry --seq_len 7 --fit_stride 1 --fit_points 0

全量
python .\teamC_aurora\predict_teamC_aurora.py --processed_dir "E:\pycharm\Agno_prediction\teamB\outputs\run_teamB_jiaozuo_20260228_184032\processed" --cloud_img_dir "E:\pycharm\Agno_prediction\dataset\cloud_img" --y_resident --weight_min 0.0 --fit_stride 1 --fit_points 0



'''

import argparse
import glob
import json
import os
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

try:
    from tqdm import tqdm
except Exception:
    tqdm = None


# =========================
# 行业 -> 模型目录名 映射
# =========================
TARGETS = {
    "y_agri": "aurora_y_agri",
    "y_resident": "aurora_y_resident",
    "y_proxy_industry": "aurora_y_proxy_industry",
    "y_total": "aurora_y_total",
}


# =========================
# Helpers
# =========================
def try_set_chinese_font():
    try:
        plt.rcParams["font.sans-serif"] = ["SimHei", "Arial Unicode MS", "Microsoft YaHei", "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False
    except Exception:
        pass


def normp(p: str) -> str:
    return os.path.normpath(p).rstrip("\\/") if p else p


def ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def resolve_ckpt_dir(ckpt_root: str) -> str:
    """
    ckpt_root 可以是：
    - 训练输出根目录（root 下可能直接有 model.safetensors）
    - 或包含 checkpoint-* 的目录
    - 或直接给 checkpoint-xxxxx 目录
    - 或误传到 optimizer.pt（会回退到目录）
    返回真正可 from_pretrained 的目录：
      1) 若 root 下有 model.safetensors/pytorch_model.bin -> root
      2) 否则选 root/checkpoint-* 中 step 最大的那个
    """
    ckpt_root = normp(ckpt_root)
    if os.path.isfile(ckpt_root):
        ckpt_root = normp(os.path.dirname(ckpt_root))

    if os.path.isdir(ckpt_root):
        if os.path.exists(os.path.join(ckpt_root, "model.safetensors")) or os.path.exists(
            os.path.join(ckpt_root, "pytorch_model.bin")
        ):
            return ckpt_root

    ckpts = glob.glob(os.path.join(ckpt_root, "checkpoint-*"))
    if not ckpts:
        return ckpt_root

    def step_num(p: str) -> int:
        m = re.search(r"checkpoint-(\d+)", os.path.basename(p))
        return int(m.group(1)) if m else -1

    ckpts.sort(key=step_num)
    return ckpts[-1]


def build_cloud_index(img_root: str) -> Dict[str, str]:
    """递归扫描 cloud_img，建立 YYYYMMDD -> filepath 映射"""
    idx: Dict[str, str] = {}
    img_root = normp(img_root)
    if not img_root or not os.path.isdir(img_root):
        return idx
    pat = re.compile(r"(20\d{2}[01]\d[0-3]\d)")
    files: List[str] = []
    for ext in ("png", "jpg", "jpeg", "webp"):
        files += glob.glob(os.path.join(img_root, f"**/*.{ext}"), recursive=True)
    for fp in files:
        m = pat.search(os.path.basename(fp))
        if m:
            idx[m.group(1)] = fp
    return idx


def load_weights_map_from_csv(csv_path: str, key_col: str = "label_start", value_col: str = "weight") -> Dict[str, float]:
    """
    读取 RobustTSF 输出的 window weight：key_col -> value_col
    返回 dict: 'YYYYMMDD' -> float
    """
    csv_path = normp(csv_path)
    if not csv_path or not os.path.exists(csv_path):
        return {}
    w = pd.read_csv(csv_path)
    if key_col not in w.columns or value_col not in w.columns:
        return {}

    w[key_col] = pd.to_datetime(w[key_col], errors="coerce")
    w = w.dropna(subset=[key_col])
    w["k"] = w[key_col].dt.strftime("%Y%m%d")
    w[value_col] = pd.to_numeric(w[value_col], errors="coerce").fillna(0.0).astype(float)
    return dict(zip(w["k"], w[value_col]))


def load_weights_map(processed_dir: str) -> Dict[str, float]:
    processed_dir = normp(processed_dir)
    fp = os.path.join(processed_dir, "window_scores_and_weights.csv")
    return load_weights_map_from_csv(fp, key_col="label_start", value_col="weight")


def weights_for_dates(dates: pd.DatetimeIndex, wmap: Dict[str, float], default_w: float = 1.0) -> np.ndarray:
    """对齐到 y 的每一天，得到 weight 向量"""
    out = np.empty((len(dates),), dtype=np.float32)
    for i, d in enumerate(dates):
        k = pd.Timestamp(d).strftime("%Y%m%d")
        out[i] = float(wmap.get(k, default_w))
    return out


def load_weather(processed_dir: str) -> Optional[pd.DataFrame]:
    processed_dir = normp(processed_dir)
    fp = os.path.join(processed_dir, "weather_daily.parquet")
    if not os.path.exists(fp):
        return None
    df = pd.read_parquet(fp)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df.dropna(subset=["date"]).sort_values("date").set_index("date")
    else:
        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index, errors="coerce")
        df = df.sort_index()
    return df


def clean_series(s: pd.Series) -> Tuple[pd.Series, np.ndarray]:
    """
    返回：
    - 清洗后的数值序列（用于 scaler/模型）
    - observed_mask（原始是否观测到：非 NaN 且 finite）
    """
    x = pd.to_numeric(s, errors="coerce").astype("float32")
    x = x.replace([np.inf, -np.inf], np.nan)
    observed = np.isfinite(x.to_numpy())
    x = x.interpolate(limit_direction="both").ffill().bfill()
    return x, observed.astype(np.int32)


def load_y(processed_dir: str, target_col: str) -> Tuple[pd.Series, pd.DatetimeIndex, np.ndarray]:
    processed_dir = normp(processed_dir)
    fp = os.path.join(processed_dir, "y_wide_filled.parquet")
    if not os.path.exists(fp):
        raise FileNotFoundError(fp)
    df = pd.read_parquet(fp)
    if "date" not in df.columns:
        raise ValueError("y_wide_filled.parquet 必须包含 date 列")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)

    if target_col not in df.columns:
        raise ValueError(f"target_col={target_col} 不在列中：{df.columns.tolist()}")

    y_clean, observed_mask = clean_series(df[target_col])
    dates = pd.DatetimeIndex(df["date"])
    return y_clean, dates, observed_mask


def pick_topk_exog(weather_df: Optional[pd.DataFrame], y: pd.Series, topk: int) -> List[str]:
    if weather_df is None:
        return []
    num_cols = [c for c in weather_df.columns if pd.api.types.is_numeric_dtype(weather_df[c])]
    if not num_cols:
        return []

    corr_list = []
    for c in num_cols:
        s = pd.to_numeric(weather_df[c], errors="coerce")
        if s.notna().sum() < 10:
            continue
        s2 = s.reindex(y.index)
        corr = y.corr(s2)
        if pd.notna(corr):
            corr_list.append((c, float(corr)))
    corr_list.sort(key=lambda x: abs(x[1]), reverse=True)
    return [c for c, _ in corr_list[: max(1, topk)]]

def load_window_text_map(csv_path: str) -> Dict[Tuple[str, str], str]:
    """
    读取 TeamD 输出的 window_text.csv
    期望至少包含列: date, region, text
    返回: {(YYYYMMDD, region): text}
    """
    csv_path = normp(csv_path)
    if not csv_path or not os.path.exists(csv_path):
        return {}

    df = pd.read_csv(csv_path)
    need = {"date", "region", "text"}
    if not need.issubset(set(df.columns)):
        raise ValueError(f"window_text.csv 缺少必要列 {need}，实际列: {df.columns.tolist()}")

    df["date"] = df["date"].astype(str).str.replace(r"[^0-9]", "", regex=True).str[:8]
    df["region"] = df["region"].astype(str).str.strip()
    df["text"] = df["text"].astype(str).fillna("").str.strip()

    df = df[(df["date"] != "") & (df["region"] != "") & (df["text"] != "")]
    out: Dict[Tuple[str, str], str] = {}
    for _, r in df.iterrows():
        out[(r["date"], r["region"])] = r["text"]
    return out


def fallback_weather_text(
    region: str,
    date_yyyymmdd: str,
    target: str,
    weather_df: Optional[pd.DataFrame],
    exog_cols: List[str],
    weight_value: float,
) -> str:
    parts = []
    if weather_df is not None:
        dt = pd.to_datetime(date_yyyymmdd, format="%Y%m%d", errors="coerce")
        if pd.notna(dt) and dt in weather_df.index:
            row = weather_df.loc[dt]
            for c in exog_cols:
                v = row.get(c, np.nan)
                if pd.notna(v):
                    try:
                        parts.append(f"{c}={float(v):.3f}")
                    except Exception:
                        pass
    return (
        f"region={region}; date={date_yyyymmdd}; target={target}; "
        f"robust_weight={float(weight_value):.3f}; weather: " + ", ".join(parts)
    )


def build_text_from_teamd(
    region: str,
    date_yyyymmdd: str,
    target: str,
    weather_df: Optional[pd.DataFrame],
    exog_cols: List[str],
    weight_value: float,
    window_text_map: Dict[Tuple[str, str], str],
) -> str:
    """
    单日文本：rolling 1-step 用这个
    优先用 TeamD 的 window_text；没有再回退天气摘要
    """
    key = (str(date_yyyymmdd), str(region).strip())
    txt = window_text_map.get(key, "").strip()
    if txt:
        return (
            f"region={region}; date={date_yyyymmdd}; target={target}; "
            f"robust_weight={float(weight_value):.3f}; events: {txt}"
        )
    return fallback_weather_text(region, date_yyyymmdd, target, weather_df, exog_cols, weight_value)


def build_horizon_text_from_teamd(
    region: str,
    date_list: List[str],
    target: str,
    weather_df: Optional[pd.DataFrame],
    exog_cols: List[str],
    weight_value: float,
    window_text_map: Dict[Tuple[str, str], str],
) -> str:
    """
    多步未来预测用一个文本输入，所以把 forecast origin + future horizon 内可见事件拼起来。
    如果一个都没有，再回退到最后一天的天气摘要。
    """
    chunks = []
    for d in date_list:
        key = (str(d), str(region).strip())
        txt = window_text_map.get(key, "").strip()
        if txt:
            chunks.append(f"[{d}] {txt}")

    if chunks:
        merged = " ".join(chunks)
        return (
            f"region={region}; target={target}; robust_weight={float(weight_value):.3f}; "
            f"horizon_events: {merged}"
        )

    last_date = date_list[0] if len(date_list) > 0 else ""
    return fallback_weather_text(region, last_date, target, weather_df, exog_cols, weight_value)


def build_effective_text(
    disable_text: bool,
    region: str,
    date_or_dates,
    target: str,
    weather_df: Optional[pd.DataFrame],
    exog_cols: List[str],
    weight_value: float,
    window_text_map: Dict[Tuple[str, str], str],
    is_horizon: bool = False,
) -> str:
    if disable_text:
        return (
            f"region={region}; target={target}; text_branch=DISABLED; "
            f"robust_weight={float(weight_value):.3f}"
        )
    if is_horizon:
        return build_horizon_text_from_teamd(
            region,
            date_or_dates,
            target,
            weather_df,
            exog_cols,
            weight_value,
            window_text_map,
        )
    return build_text_from_teamd(
        region,
        date_or_dates,
        target,
        weather_df,
        exog_cols,
        weight_value,
        window_text_map,
    )


def inverse_scaler_partial(scaler: StandardScaler, x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    out = np.full_like(x, np.nan, dtype=np.float32)
    mask = np.isfinite(x)
    if mask.any():
        inv = scaler.inverse_transform(x[mask].reshape(-1, 1)).reshape(-1)
        out[mask] = inv.astype(np.float32)
    return out


def tokenize_text(tokenizer, text: str, max_len: int) -> Dict[str, torch.Tensor]:
    d = tokenizer(
        text,
        padding="max_length",
        truncation=True,
        max_length=max_len,
        return_tensors="pt",
    )
    return {
        "text_input_ids": d["input_ids"],
        "text_attention_mask": d["attention_mask"],
        "text_token_type_ids": d.get("token_type_ids", torch.zeros_like(d["input_ids"])),
    }


def model_predict_samples(
    model,
    x_scaled_1d: np.ndarray,
    pred_len: int,
    num_samples: int,
    vision_img: Image.Image,
    text_tokens: Dict[str, torch.Tensor],
    device: torch.device,
) -> np.ndarray:
    """
    推理：返回 [S, pred_len]
    """
    x_t = torch.tensor(x_scaled_1d, dtype=torch.float32, device=device).unsqueeze(0)  # [1, L]
    vision_ids = [vision_img] if vision_img is not None else None

    with torch.no_grad():
        out = model(
            input_ids=x_t,
            vision_ids=vision_ids,
            labels=None,
            num_samples=int(num_samples),
            max_output_length=int(pred_len),
            **{k: v.to(device) for k, v in text_tokens.items()},
        )
    preds = out.logits  # [1, S, pred_len]
    if preds is None:
        raise RuntimeError("模型输出 logits=None，推理未走通。")
    p = preds.detach().cpu().numpy()
    if p.ndim != 3:
        raise ValueError(f"Unexpected logits shape: {p.shape}")
    return p[0]


def weighted_mae_rmse_mape(y_true: np.ndarray, y_pred: np.ndarray, w: np.ndarray) -> Dict[str, float]:
    y_true = y_true.astype(np.float64)
    y_pred = y_pred.astype(np.float64)
    w = w.astype(np.float64)

    mask = np.isfinite(y_true) & np.isfinite(y_pred) & np.isfinite(w) & (w > 0)
    if not mask.any():
        return {"MAE": float("nan"), "RMSE": float("nan"), "MAPE(%)": float("nan"), "N": 0}

    yt = y_true[mask]
    yp = y_pred[mask]
    ww = w[mask]
    ww = ww / (ww.sum() + 1e-12)

    err = yp - yt
    mae = float(np.sum(np.abs(err) * ww))
    rmse = float(np.sqrt(np.sum((err ** 2) * ww)))
    mape = float(np.sum((np.abs(err) / (np.abs(yt) + 1e-8)) * ww) * 100.0)
    return {"MAE": mae, "RMSE": rmse, "MAPE(%)": mape, "N": int(mask.sum())}


def pick_targets_from_flags(args) -> List[str]:
    if args.all:
        return ["y_proxy_industry", "y_agri", "y_resident"]

    picked = []
    if args.y_agri:
        picked.append("y_agri")
    if args.y_resident:
        picked.append("y_resident")
    if args.y_proxy_industry:
        picked.append("y_proxy_industry")

    if picked:
        return picked

    # 兼容旧参数 target_cols：没给 flag 就走 target_cols
    t = [x.strip() for x in args.target_cols.split(",") if x.strip()]
    return t if t else ["y_proxy_industry", "y_agri", "y_resident"]


# =========================
# Main
# =========================
def main():
    parser = argparse.ArgumentParser("TeamC Aurora - predict by industry (keep full features)")

    parser.add_argument("--processed_dir", type=str, required=True)
    parser.add_argument("--cloud_img_dir", type=str, required=True)

    # 新增：训练 outputs 根目录（默认按你项目）
    parser.add_argument(
        "--outputs_root",
        type=str,
        default=r"teamC_aurora\outputs",
        help="训练输出根目录（包含 aurora_y_agri / aurora_y_resident / aurora_y_proxy_industry）",
    )

    # 新增：预测输出根目录（默认按你项目）
    parser.add_argument(
        "--prediction_root",
        type=str,
        default=r"teamC_aurora\outputs\prediction",
        help="预测输出根目录（最终会生成 prediction/<行业>/pred_时间戳/ ...）",
    )

    parser.add_argument(
        "--window_text_csv",
        type=str,
        default=r"teamD\outputs\aurora_inputs\text_desc\window_text.csv",
        help="TeamD 输出的按日文本描述 csv",
    )

    # 行业开关（你要的 --y_agri 这种）
    parser.add_argument("--y_agri", action="store_true")
    parser.add_argument("--y_resident", action="store_true")
    parser.add_argument("--y_proxy_industry", action="store_true")
    parser.add_argument("--all", action="store_true")

    # 兼容旧用法：仍支持传 target_cols
    parser.add_argument("--target_cols", type=str, default="y_proxy_industry,y_agri,y_resident")

    parser.add_argument("--region_name", type=str, default="焦作")
    parser.add_argument("--seq_len", type=int, default=30)
    parser.add_argument("--pred_len", type=int, default=7)
    parser.add_argument("--num_samples", type=int, default=20)
    parser.add_argument("--topk_exog", type=int, default=8)
    parser.add_argument("--max_text_len", type=int, default=128)
    parser.add_argument("--fit_quantile", type=float, default=0.50, help="rolling 1-step 拟合使用的分位数，0~1，默认0.50")
    parser.add_argument("--forecast_quantile", type=float, default=0.50, help="未来预测点使用的分位数，0~1，默认0.50")

    # rolling 回测
    parser.add_argument("--fit_stride", type=int, default=2)
    parser.add_argument("--fit_points", type=int, default=800)
    parser.add_argument("--plot_tail_days", type=int, default=120)
    parser.add_argument("--disable_rolling", action="store_true", help="只做未来预测，不做 rolling 1-step（加速用）")

    # RobustTSF 权重
    parser.add_argument("--weight_min", type=float, default=0.6)
    parser.add_argument("--weight_default", type=float, default=1.0)
    parser.add_argument("--weighted_metrics", action="store_true")

    # ABLATION 入口兼容
    parser.add_argument("--output_dir", type=str, default=None, help="若提供，则直接保存到该目录")
    parser.add_argument("--use_robust", action="store_true", help="是否启用 robust 权重")
    parser.add_argument("--robust_csv", type=str, default=None, help="robust 权重 csv 路径")
    parser.add_argument("--robust_key_col", type=str, default="label_start")
    parser.add_argument("--robust_value_col", type=str, default="weight")

    # 模态消融：默认三模态都开
    parser.add_argument("--disable_text", action="store_true", help="关闭文本模态")
    parser.add_argument("--disable_cloud", action="store_true", help="关闭云图模态")

    args = parser.parse_args()
    if not (0.0 <= float(args.fit_quantile) <= 1.0):
        raise ValueError(f"--fit_quantile 必须在 [0,1]，当前={args.fit_quantile}")
    if not (0.0 <= float(args.forecast_quantile) <= 1.0):
        raise ValueError(f"--forecast_quantile 必须在 [0,1]，当前={args.forecast_quantile}")
    try_set_chinese_font()

    # import 路径：确保可从项目根跑
    this_file = Path(__file__).resolve()
    cur = this_file.parent
    project_root = None
    for _ in range(6):
        if (cur / "teamC_aurora").is_dir():
            project_root = cur
            break
        cur = cur.parent
    if project_root is None:
        project_root = this_file.parent

    import sys
    teamC_dir = project_root / "teamC_aurora"
    if str(teamC_dir) not in sys.path:
        sys.path.insert(0, str(teamC_dir))

    from aurora.modeling_aurora import AuroraForPrediction
    from utils.pretrain_dataset import GLOBAL_TOKENIZER

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[device] {device}")

    processed_dir = normp(args.processed_dir)
    cloud_img_dir = normp(args.cloud_img_dir)
    outputs_root = normp(args.outputs_root)
    prediction_root = normp(args.prediction_root)

    # 全局数据（权重/天气/云图索引）
    if args.use_robust:
        robust_csv = normp(args.robust_csv) if args.robust_csv else os.path.join(processed_dir, "window_scores_and_weights.csv")
        wmap = load_weights_map_from_csv(
            robust_csv,
            key_col=args.robust_key_col,
            value_col=args.robust_value_col,
        )
        print(f"[weights] use_robust=True, loaded days = {len(wmap)} from {robust_csv}")
    else:
        wmap = {}
        print("[weights] use_robust=False, all weights fallback to weight_default")
    weather_df = load_weather(processed_dir)
    cloud_idx = build_cloud_index(cloud_img_dir)
    print(f"[cloud] indexed files = {len(cloud_idx)}")
    window_text_csv = normp(args.window_text_csv)
    window_text_map = load_window_text_map(window_text_csv)
    print(f"[teamD_text] loaded rows = {len(window_text_map)} from {window_text_csv}")
    blank_img = Image.new("RGB", (224, 224), color=(255, 255, 255))

    targets = pick_targets_from_flags(args)
    print(f"[targets] {targets}")
    print(f"[modalities] disable_text={args.disable_text}, disable_cloud={args.disable_cloud}")

    run_id = time.strftime("pred_%Y%m%d_%H%M%S")

    # 每个行业分别加载模型并输出到 prediction/<行业>/<run_id>/
    for target_col in targets:
        if target_col not in TARGETS:
            raise ValueError(f"未知 target_col={target_col}，可选：{list(TARGETS.keys())}")

        model_root = os.path.join(outputs_root, TARGETS[target_col])
        if not os.path.isdir(model_root):
            raise FileNotFoundError(f"找不到该行业模型目录：{model_root}")

        ckpt = resolve_ckpt_dir(model_root)
        print(f"\n===== target = {target_col} =====")
        print(f"[load] ckpt = {ckpt}")

        model = AuroraForPrediction.from_pretrained(ckpt).to(device)
        model.eval()

        # 输出目录：若指定 output_dir，则直接写入；否则沿用 prediction/<行业>/<run_id>/
        if args.output_dir:
            if len(targets) != 1:
                raise ValueError("当使用 --output_dir 时，一次只允许跑 1 个 target")
            save_root = ensure_dir(Path(args.output_dir))
        else:
            save_root = ensure_dir(Path(prediction_root) / target_col / run_id)
        plots_dir = ensure_dir(save_root / "plots")

        # 记录本次运行信息
        run_info = vars(args).copy()
        run_info["target"] = target_col
        run_info["ckpt_resolved"] = ckpt
        run_info["device"] = str(device)
        (save_root / "run_info.json").write_text(json.dumps(run_info, ensure_ascii=False, indent=2), encoding="utf-8")

        # 读取 y
        y, dates, observed_mask = load_y(processed_dir, target_col)
        y.index = dates

        # 对齐 RobustTSF 权重
        w_vec = weights_for_dates(dates, wmap, default_w=float(args.weight_default))

        # 标准化
        scaler = StandardScaler()
        y_scaled_all = scaler.fit_transform(y.to_numpy().reshape(-1, 1)).reshape(-1).astype("float32")
        y_scaled_all = np.nan_to_num(y_scaled_all, nan=0.0, posinf=0.0, neginf=0.0).astype("float32")

        exog_cols = pick_topk_exog(weather_df, y, args.topk_exog)
        print(f"[text] topk_exog = {exog_cols}")

        # -------------------------
        # A) 最后一次未来预测（pred_len 天）
        # -------------------------
        if len(y_scaled_all) < args.seq_len:
            raise ValueError(f"{target_col} 历史长度不足 seq_len={args.seq_len}")

        x_hist_scaled = y_scaled_all[-args.seq_len:]
        hist_dates = dates[-args.seq_len:]
        last_date_str = dates[-1].strftime("%Y%m%d")
        last_w = float(w_vec[-1])

        future_dates = pd.date_range(dates[-1] + pd.Timedelta(days=1), periods=args.pred_len, freq="D")
        horizon_dates = [last_date_str] + [d.strftime("%Y%m%d") for d in future_dates]

        text_last = build_effective_text(
            args.disable_text,
            args.region_name,
            horizon_dates,
            target_col,
            weather_df,
            exog_cols,
            last_w,
            window_text_map,
            is_horizon=True,
        )
        text_tokens = tokenize_text(GLOBAL_TOKENIZER, text_last, args.max_text_len)

        future_img = blank_img
        preds_scaled = model_predict_samples(
            model=model,
            x_scaled_1d=x_hist_scaled,
            pred_len=args.pred_len,
            num_samples=args.num_samples,
            vision_img=future_img,
            text_tokens=text_tokens,
            device=device,
        )  # [S, pred_len]

        p10 = np.quantile(preds_scaled, 0.10, axis=0)
        p50 = np.quantile(preds_scaled, 0.50, axis=0)
        p90 = np.quantile(preds_scaled, 0.90, axis=0)

        forecast_q = float(args.forecast_quantile)
        point = np.quantile(preds_scaled, forecast_q, axis=0)

        point_u = scaler.inverse_transform(point.reshape(-1, 1)).reshape(-1)
        p10_u = scaler.inverse_transform(p10.reshape(-1, 1)).reshape(-1)
        p90_u = scaler.inverse_transform(p90.reshape(-1, 1)).reshape(-1)

        q_name = f"Q{int(round(forecast_q * 100))}"

        forecast_df = pd.DataFrame(
            {
                "date": future_dates,
                f"pred_point({q_name})": point_u,
                "pred_p10": p10_u,
                "pred_p90": p90_u,
            }
        )
        forecast_csv = save_root / "forecast_future.csv"
        forecast_df.to_csv(forecast_csv, index=False, encoding="utf-8-sig")
        print(f"[save] {forecast_csv}")

        plt.figure(figsize=(12, 5))
        plt.plot(hist_dates, y.to_numpy()[-args.seq_len:], label="真实历史")
        plt.plot(future_dates, point_u, label=f"预测点({q_name})")
        plt.fill_between(future_dates, p10_u, p90_u, alpha=0.2, label="P10–P90")
        plt.title(f"未来{args.pred_len}天预测：{target_col}")
        plt.xlabel("日期")
        plt.ylabel("值")
        plt.legend()
        fig1 = plots_dir / "forecast_last.png"
        plt.tight_layout()
        plt.savefig(fig1, dpi=640)
        plt.close()
        print(f"[save] {fig1}")

        if args.disable_rolling:
            print("[rolling] disabled by --disable_rolling")
            continue

        # -------------------------
        # B) rolling 1-step 拟合（结合 RobustTSF 权重）
        # -------------------------
        n = len(y_scaled_all)
        start = args.seq_len
        end = n - 1

        indices_all = list(range(start, end + 1, max(1, args.fit_stride)))
        if args.fit_points and args.fit_points > 0:
            indices_all = indices_all[-args.fit_points:]

        # ✅ rolling 拟合：对所有点都预测（保证橙线连续可见）
        indices = indices_all

        # 仅用于提示：哪些点会进入指标口径
        indices_eval = [i for i in indices_all if float(w_vec[i]) >= float(args.weight_min)]
        print(
            f"[fit] indices(all)={len(indices_all)} -> eval_points(weight>={args.weight_min})={len(indices_eval)} "
            f"(rolling will predict for all indices_all to make fit line visible)"
        )

        fitted_scaled = np.full((n,), np.nan, dtype=np.float32)
        it = indices if tqdm is None else tqdm(indices, desc=f"rolling_fit({target_col})", ncols=100)

        for i in it:
            x_scaled = y_scaled_all[i - args.seq_len : i]
            date_i = dates[i].strftime("%Y%m%d")
            w_i = float(w_vec[i])

            if args.disable_cloud:
                vision_img = blank_img
            else:
                fp = cloud_idx.get(date_i)
                if fp and os.path.exists(fp):
                    try:
                        vision_img = Image.open(fp).convert("RGB")
                    except Exception:
                        vision_img = blank_img
                else:
                    vision_img = blank_img

            text_i = build_effective_text(
                args.disable_text,
                args.region_name,
                date_i,
                target_col,
                weather_df,
                exog_cols,
                w_i,
                window_text_map,
                is_horizon=False,
            )
            text_tokens_i = tokenize_text(GLOBAL_TOKENIZER, text_i, args.max_text_len)

            rolling_samples = max(3, min(int(args.num_samples), 10))

            pred1_samples = model_predict_samples(
                model=model,
                x_scaled_1d=x_scaled,
                pred_len=1,
                num_samples=rolling_samples,
                vision_img=vision_img,
                text_tokens=text_tokens_i,
                device=device,
            )  # [S, 1]

            #fitted_scaled[i] = float(pred1_samples.mean())
            fit_q = float(args.fit_quantile)
            fitted_scaled[i] = float(np.quantile(pred1_samples.reshape(-1), fit_q))

        fitted_u = inverse_scaler_partial(scaler, fitted_scaled)
        fit_df = pd.DataFrame(
            {
                "date": dates,
                "y_true": y.to_numpy(),
                "y_fit_1step": fitted_u,
                "is_observed": observed_mask,
                "robust_weight": w_vec,
            }
        )
        fit_csv = save_root / "fit_1step.csv"
        fit_df.to_csv(fit_csv, index=False, encoding="utf-8-sig")
        print(f"[save] {fit_csv}")

        # =====【新增】过滤明显不合理的预测值，避免1~2个点拉爆图和指标 =====
        pred_col = "y_fit_1step"
        true_col = "y_true"

        if pred_col in fit_df.columns and true_col in fit_df.columns:
            y_true_arr = fit_df[true_col].astype(float).to_numpy()
            y_pred_arr = fit_df[pred_col].astype(float).to_numpy()

            # 用真实值的分位数动态确定“合理范围”
            q99 = np.nanquantile(y_true_arr, 0.99)
            upper = max(10.0 * q99, q99 + 1e-6)  # 上限：真实值99分位的10倍
            lower = 0.0  # 电量业务：不应为负

            bad = np.isfinite(y_pred_arr) & ((y_pred_arr < lower) | (y_pred_arr > upper))
            if bad.any():
                bad_rows = fit_df.loc[bad, ["date", true_col, pred_col, "robust_weight"]].copy()
                bad_rows["abs_pred"] = np.abs(bad_rows[pred_col].astype(float))
                bad_rows = bad_rows.sort_values("abs_pred", ascending=False).head(10)

                print(f"[warn] {target_col}: insane predictions detected -> set to NaN. bounds=[{lower}, {upper}]")
                print(bad_rows.to_string(index=False))

                # 关键：把离群预测置 NaN（这样既不破坏真实值，也不让指标/画图被毁）
                fit_df.loc[bad, pred_col] = np.nan
        # =====【新增结束】=====

        # 指标：只在观测点 + 有预测值 + 权重>=阈值
        m_eval = (
                (fit_df["is_observed"].to_numpy() == 1)
                & np.isfinite(fit_df["y_fit_1step"].to_numpy())
                & (fit_df["robust_weight"].to_numpy() >= float(args.weight_min))
        )
        y_true_eval = fit_df.loc[m_eval, "y_true"].to_numpy()
        y_pred_eval = fit_df.loc[m_eval, "y_fit_1step"].to_numpy()
        w_eval = fit_df.loc[m_eval, "robust_weight"].to_numpy()

        if args.weighted_metrics:
            metrics_core = weighted_mae_rmse_mape(y_true_eval, y_pred_eval, w_eval)
        else:
            if len(y_true_eval) == 0:
                metrics_core = {"MAE": float("nan"), "RMSE": float("nan"), "MAPE(%)": float("nan"), "N": 0}
            else:
                err = y_pred_eval - y_true_eval
                metrics_core = {
                    "MAE": float(np.mean(np.abs(err))),
                    "RMSE": float(np.sqrt(np.mean(err ** 2))),
                    "MAPE(%)": float(np.mean(np.abs(err) / (np.abs(y_true_eval) + 1e-8)) * 100.0),
                    "N": int(len(err)),
                }

        metrics = {
            "target": target_col,
            "ckpt": ckpt,
            "weight_min": float(args.weight_min),
            "weighted_metrics": bool(args.weighted_metrics),
            "eval_points": int(metrics_core["N"]),
            "MAE": float(metrics_core["MAE"]),
            "RMSE": float(metrics_core["RMSE"]),
            "MAPE(%)": float(metrics_core["MAPE(%)"]),
            "fit_quantile": float(args.fit_quantile),
            "forecast_quantile": float(args.forecast_quantile),
        }
        (save_root / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[save] {save_root / 'metrics.json'}")

        metrics_txt = f"1-step(观测&weight≥{args.weight_min}) MAE={metrics['MAE']:.4f}, RMSE={metrics['RMSE']:.4f}, MAPE={metrics['MAPE(%)']:.2f}%"

        dplot = fit_df.copy()
        dplot["date"] = pd.to_datetime(dplot["date"])
        dplot = dplot[dplot["is_observed"] == 1]

        plt.figure(figsize=(14, 5))

        # 蓝线：轻一点，避免盖住
        plt.plot(
            dplot["date"], dplot["y_true"],
            label="真实(观测)", linewidth=1.6, alpha=0.75, zorder=1
        )

        # —— 关键：判断拟合点是否稀疏；稀疏就用 scatter，不稀疏才用连线 —— #
        y_fit = dplot["y_fit_1step"].to_numpy()
        mask_fit = np.isfinite(y_fit)
        ratio = float(mask_fit.mean()) if len(mask_fit) else 0.0

        if ratio >= 0.5:
            # 拟合点足够多：用线 + marker，保证看得见
            plt.plot(
                dplot["date"], dplot["y_fit_1step"],
                label="拟合(1-step)", linewidth=2.4, alpha=0.95,
                zorder=3, marker=".", markevery=max(1, len(dplot) // 200)
            )
        else:
            # 拟合点很稀疏：用散点更符合事实（你现在就是这种情况）
            plt.scatter(
                dplot.loc[mask_fit, "date"],
                dplot.loc[mask_fit, "y_fit_1step"],
                s=10, alpha=0.7, label="拟合(1-step,点)", zorder=3
            )

        # 再额外标出参与指标口径的“有效点”（weight>=阈值）
        if "robust_weight" in dplot.columns:
            w_th = float(args.weight_min)
            w = dplot["robust_weight"].to_numpy()
            mask_eval = mask_fit & np.isfinite(w) & (w >= w_th)
            if mask_eval.any():
                plt.scatter(
                    dplot.loc[mask_eval, "date"],
                    dplot.loc[mask_eval, "y_fit_1step"],
                    s=14, alpha=0.55,
                    label=f"拟合有效点(weight≥{args.weight_min})",
                    zorder=4,
                )

        plt.title(f"整体拟合：{target_col}（{metrics_txt}）")
        plt.xlabel("日期")
        plt.ylabel("值")
        plt.legend()
        fig2 = plots_dir / "fit_full.png"
        plt.tight_layout()
        plt.savefig(fig2, dpi=160)
        plt.close()
        print(f"[save] {fig2}")

        tail = int(args.plot_tail_days)
        if tail > 0 and len(dplot) > 0:
            d_tail = dplot.iloc[-min(tail, len(dplot)):]

            plt.figure(figsize=(14, 5))

            # 蓝线：稍微透明一点，避免盖住橙线
            plt.plot(
                d_tail["date"],
                d_tail["y_true"],
                label="真实(最近)",
                linewidth=1.6,
                alpha=0.75,
                zorder=1,
            )

            # 橙线：更粗 + 更高层级，确保可见（即使与真实线重合也能看到边缘）
            plt.plot(
                d_tail["date"],
                d_tail["y_fit_1step"],
                label="拟合(最近)",
                linewidth=2.4,
                alpha=0.95,
                zorder=3,
            )

            # ✅ 把 weight>=阈值 的拟合点标出来（这些点就是你算指标时用到的点）
            # 如果你列名不是 robust_weight，这里改成你实际的权重列名
            if "robust_weight" in d_tail.columns:
                w_th = float(args.weight_min)
                y_fit = d_tail["y_fit_1step"].to_numpy()
                w = d_tail["robust_weight"].to_numpy()

                mask_scatter = np.isfinite(y_fit) & np.isfinite(w) & (w >= w_th)
                if mask_scatter.any():
                    plt.scatter(
                        d_tail.loc[mask_scatter, "date"],
                        d_tail.loc[mask_scatter, "y_fit_1step"],
                        s=12,
                        alpha=0.55,
                        label=f"拟合有效点(weight≥{args.weight_min})",
                        zorder=4,
                    )
                else:
                    # 可选：给个提示，避免你以为“又没画出来”
                    plt.text(
                        0.01,
                        0.95,
                        f"最近窗口内 weight≥{args.weight_min} 的拟合点为 0（指标点为空）",
                        transform=plt.gca().transAxes,
                        fontsize=10,
                        va="top",
                    )

            plt.title(f"最近{min(tail, len(dplot))}天拟合：{target_col}")
            plt.xlabel("日期")
            plt.ylabel("值")
            plt.legend()

            fig3 = plots_dir / "fit_last.png"
            plt.tight_layout()
            plt.savefig(fig3, dpi=160)
            plt.close()
            print(f"[save] {fig3}")

    print(f"\nDONE. outputs saved to: {prediction_root}")


if __name__ == "__main__":
    main()
