# -*- coding: utf-8 -*-
from __future__ import annotations

import json
import os
import re
from glob import glob
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset, ConcatDataset
from tqdm import tqdm
from transformers import BertTokenizer


def _load_parquet_or_csv(path_no_ext: str) -> pd.DataFrame:
    """优先 parquet，其次 csv。"""
    p_parq = path_no_ext if path_no_ext.endswith(".parquet") else path_no_ext + ".parquet"
    p_csv = path_no_ext if path_no_ext.endswith(".csv") else path_no_ext + ".csv"
    if os.path.exists(p_parq):
        return pd.read_parquet(p_parq)
    if os.path.exists(p_csv):
        return pd.read_csv(p_csv)
    raise FileNotFoundError(f"Not found parquet/csv for: {path_no_ext}")


def _try_load_tokenizer() -> BertTokenizer:
    """优先项目内 aurora/bert_config。"""
    this_dir = os.path.dirname(os.path.abspath(__file__))
    cand = os.path.normpath(os.path.join(this_dir, "..", "aurora", "bert_config"))
    try:
        return BertTokenizer.from_pretrained(cand)
    except Exception:
        return BertTokenizer.from_pretrained("bert-base-uncased")


GLOBAL_TOKENIZER = _try_load_tokenizer()


def generate_pretrain_dataset(data_dir: str, seq_len: int, pred_len: int):
    """
    兼容两种模式：
    1) 原作者预训练：data_dir/monash_csv_downsmp + data_dir/text
    2) TeamB processed：data_dir 直接指向 processed（有 y_wide_filled/master/weather/weights）
    """
    time_path = os.path.join(data_dir, "monash_csv_downsmp")
    text_path = os.path.join(data_dir, "text")
    if os.path.isdir(time_path) and os.path.isdir(text_path):
        files = os.listdir(time_path)
        datasets = []
        print("Loading Pretrain Datasets (monash_csv_downsmp)...")
        for time_file in tqdm(files):
            try:
                if time_file.endswith(".csv"):
                    text_file = os.path.splitext(time_file)[0] + ".json"
                dataset = Aurora_Single_Dataset(
                    os.path.join(time_path, time_file),
                    os.path.join(text_path, text_file),
                    seq_len,
                    pred_len,
                )
                if len(dataset) > 0:
                    datasets.append(dataset)
            except Exception:
                continue
        return ConcatDataset(datasets)

    print("Loading Dataset (TeamB processed: parquet/csv)...")
    return TeamB_Multimodal_Dataset(
        processed_dir=data_dir,
        seq_len=seq_len,
        pred_len=pred_len,
        target_col=os.getenv("AURORA_TARGET_COL", "").strip() or None,
        region_name=os.getenv("AURORA_REGION_NAME", "").strip() or "焦作",
        cloud_img_dir=os.getenv("AURORA_CLOUD_IMG_DIR", "").strip() or None,
        topk_exog=int(os.getenv("AURORA_TOPK_EXOG", "8")),
        max_text_len=125,
        min_y_nonnull_ratio=float(os.getenv("AURORA_MIN_Y_NONNULL", "0.8")),
        min_weight=float(os.getenv("AURORA_MIN_WEIGHT", "0.0")),
    )


class Aurora_Single_Dataset(Dataset):
    """原作者版本（保留不动）"""

    def __init__(self, root_path, text_root_path, seq_len, pred_len):
        self.root_path = root_path
        self.text_root_path = text_root_path
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.interval = 2000
        self.max_length = 125
        self.scaler = StandardScaler()
        self.__read_data__()

    def _tokenize(self, texts):
        return GLOBAL_TOKENIZER(
            texts,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

    def __read_data__(self):
        raw_data = pd.read_csv(self.root_path)
        data = raw_data.drop(columns="date").values.astype("float32")
        self.data = self.scaler.fit_transform(data)
        with open(self.text_root_path, "r", encoding="utf-8") as f:
            self.text_list = json.load(f)

    def __getitem__(self, index):
        x_begin = index
        x_end = x_begin + self.seq_len
        y_begin = x_end
        y_end = y_begin + self.pred_len

        seq_x = self.data[x_begin:x_end]
        seq_y = self.data[y_begin:y_end]

        text_id = index // self.interval
        text = self.text_list[text_id]["text"]
        tok = self._tokenize(text)

        return {
            "input_ids": torch.from_numpy(np.squeeze(seq_x, axis=-1)),
            "labels": torch.from_numpy(np.squeeze(seq_y, axis=-1)),
            "text_input_ids": tok["input_ids"].squeeze(0),
            "text_attention_mask": tok["attention_mask"].squeeze(0),
            "text_token_type_ids": tok.get("token_type_ids", torch.zeros_like(tok["input_ids"])).squeeze(0),
        }

    def __len__(self):
        return len(self.data) - self.seq_len - self.pred_len + 1


class TeamB_Multimodal_Dataset(Dataset):
    """
    真·项目内数据：
    - y：默认优先读 y_wide_filled
    - 对 y_proxy_industry：优先读 raw，只用真实值，不做插值补值，并按时间硬筛
    - text：weather_daily + weights 拼结构化文本（BERT）
    - vision：云图按 YYYYMMDD 匹配（ViT）
    """

    def __init__(
        self,
        processed_dir: str,
        seq_len: int,
        pred_len: int,
        target_col: Optional[str],
        region_name: str,
        cloud_img_dir: Optional[str],
        topk_exog: int,
        max_text_len: int,
        min_y_nonnull_ratio: float,
        min_weight: float,
    ):
        self.processed_dir = processed_dir
        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)
        self.target_col = target_col
        self.region_name = region_name
        self.topk_exog = int(topk_exog)
        self.max_text_len = int(max_text_len)
        self.min_y_nonnull_ratio = float(min_y_nonnull_ratio)
        self.min_weight = float(min_weight)

        self.scaler = StandardScaler()

        self.cloud_img_dir = cloud_img_dir
        self.date2img = self._build_image_index(self.cloud_img_dir) if self.cloud_img_dir else {}
        self.blank_img = Image.new("RGB", (224, 224), color=(255, 255, 255))

        self.weights = self._load_weights()
        self.text_cache: Dict[int, Dict[str, torch.Tensor]] = {}

        self._load_tables()
        self._prepare_series_and_indices()

    # ---------- IO ----------
    def _load_tables(self):
        # 1) y：默认优先 filled；但 proxy_industry 必须优先 raw
        y_filled_path = os.path.join(self.processed_dir, "y_wide_filled")
        y_raw_path = os.path.join(self.processed_dir, "y_wide")
        master_filled_path = os.path.join(self.processed_dir, "master_daily_filled")
        master_raw_path = os.path.join(self.processed_dir, "master_daily_raw")

        prefer_raw = (self.target_col == "y_proxy_industry")

        if prefer_raw:
            if os.path.exists(y_raw_path + ".parquet") or os.path.exists(y_raw_path + ".csv"):
                self.df_y = _load_parquet_or_csv(y_raw_path)
            elif os.path.exists(master_raw_path + ".parquet") or os.path.exists(master_raw_path + ".csv"):
                self.df_y = _load_parquet_or_csv(master_raw_path)
            elif os.path.exists(y_filled_path + ".parquet") or os.path.exists(y_filled_path + ".csv"):
                print("[warn] y_proxy_industry 未找到 raw，退回到 y_wide_filled")
                self.df_y = _load_parquet_or_csv(y_filled_path)
            elif os.path.exists(master_filled_path + ".parquet") or os.path.exists(master_filled_path + ".csv"):
                print("[warn] y_proxy_industry 未找到 master_raw，退回到 master_daily_filled")
                self.df_y = _load_parquet_or_csv(master_filled_path)
            else:
                raise FileNotFoundError("processed/ 下找不到 y_wide/y_wide_filled/master_daily_*")
        else:
            if os.path.exists(y_filled_path + ".parquet") or os.path.exists(y_filled_path + ".csv"):
                self.df_y = _load_parquet_or_csv(y_filled_path)
            elif os.path.exists(y_raw_path + ".parquet") or os.path.exists(y_raw_path + ".csv"):
                self.df_y = _load_parquet_or_csv(y_raw_path)
            elif os.path.exists(master_filled_path + ".parquet") or os.path.exists(master_filled_path + ".csv"):
                # 最后兜底：用 master 里的 y
                self.df_y = _load_parquet_or_csv(master_filled_path)
            elif os.path.exists(master_raw_path + ".parquet") or os.path.exists(master_raw_path + ".csv"):
                self.df_y = _load_parquet_or_csv(master_raw_path)
            else:
                raise FileNotFoundError("processed/ 下找不到 y_wide_filled/y_wide/master_daily_*")

        # 2) weather：用于文本
        weather_path = os.path.join(self.processed_dir, "weather_daily")
        if os.path.exists(weather_path + ".parquet") or os.path.exists(weather_path + ".csv"):
            self.df_weather = _load_parquet_or_csv(weather_path)
        else:
            self.df_weather = None

        # 统一 date 索引
        self.df_y, self.dates = self._ensure_date_index(self.df_y)

        # proxy_industry 直接按时间硬筛
        if self.target_col == "y_proxy_industry":
            cutoff = pd.Timestamp("2023-07-01")
            self.df_y = self.df_y[self.df_y.index >= cutoff].copy()

        if self.df_weather is not None:
            self.df_weather, _ = self._ensure_date_index(self.df_weather)

            if self.target_col == "y_proxy_industry":
                cutoff = pd.Timestamp("2023-07-01")
                self.df_weather = self.df_weather[self.df_weather.index >= cutoff].copy()

            # 左连接到 y 的日期（weather 可能只有 117 天）
            self.df = self.df_y.join(self.df_weather, how="left", rsuffix="_w")
        else:
            self.df = self.df_y

        # 过滤后重建 dates
        self.dates = self.df_y.index.strftime("%Y%m%d").tolist()

    def _ensure_date_index(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
        df = df.copy()
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"])
            df = df.sort_values("date").set_index("date")
        else:
            # 如果 date 在 index
            if not isinstance(df.index, pd.DatetimeIndex):
                df.index = pd.to_datetime(df.index)
            df = df.sort_index()

        dates = df.index.strftime("%Y%m%d").tolist()
        return df, dates

    def _load_weights(self) -> Dict[str, float]:
        fp = os.path.join(self.processed_dir, "window_scores_and_weights.csv")
        if not os.path.exists(fp):
            return {}
        w = pd.read_csv(fp)
        # 用 label_start 对齐：label_start 对应我们窗口预测起点（x_end）
        w["label_start"] = pd.to_datetime(w["label_start"])
        mp = dict(zip(w["label_start"].dt.strftime("%Y%m%d"), w["weight"].astype(float)))
        return mp

    # ---------- target selection & cleaning ----------
    def _pick_target_col(self) -> str:
        # 只允许 y 列（避免误把气象列当 y）
        candidates = [c for c in self.df_y.columns if isinstance(c, str) and c.startswith("y_")]
        if self.target_col:
            if self.target_col not in self.df_y.columns:
                raise ValueError(f"AURORA_TARGET_COL={self.target_col} 不在 y_wide 列中。可选：{candidates[:20]}")
            return self.target_col

        if not candidates:
            raise ValueError("y_wide_filled 里没有 y_* 列，请用 AURORA_TARGET_COL 指定目标列。")

        # 选非空比例最高的那一列
        best = None
        best_ratio = -1.0
        for c in candidates:
            ratio = float(self.df_y[c].notna().mean())
            if ratio > best_ratio:
                best_ratio = ratio
                best = c

        if best_ratio < self.min_y_nonnull_ratio:
            raise ValueError(
                f"自动选到的 y 列非空比例过低（best={best}, ratio={best_ratio:.3f}），"
                f"请手动设置 AURORA_TARGET_COL。"
            )
        return best

    def _clean_and_scale_y(self, y: pd.Series, target: Optional[str] = None) -> np.ndarray:
        y = pd.to_numeric(y, errors="coerce").astype("float32")
        y = y.replace([np.inf, -np.inf], np.nan)

        # 代理工商业：只用真实值，不做插值/补值
        if target == "y_proxy_industry":
            y_np = y.to_numpy(dtype=np.float32).reshape(-1, 1)
            mask = np.isfinite(y_np[:, 0])

            if mask.sum() == 0:
                raise ValueError("y_proxy_industry 全是 NaN，无法训练。")

            self.scaler.fit(y_np[mask])

            y_scaled = np.full(len(y_np), np.nan, dtype=np.float32)
            y_scaled[mask] = self.scaler.transform(y_np[mask]).reshape(-1).astype("float32")
            return y_scaled

        # 其他目标：保持原逻辑
        y = y.interpolate(limit_direction="both")
        y = y.ffill().bfill()
        if y.isna().all():
            raise ValueError("目标 y 清洗后仍全 NaN，请确认 target_col 是否正确。")

        y_np = y.to_numpy().reshape(-1, 1)
        y_scaled = self.scaler.fit_transform(y_np).reshape(-1).astype("float32")
        y_scaled = np.nan_to_num(y_scaled, nan=0.0, posinf=0.0, neginf=0.0).astype("float32")
        return y_scaled

    def _prepare_series_and_indices(self):
        target = self._pick_target_col()
        self.target = target

        y_scaled = self._clean_and_scale_y(self.df_y[target], target)
        self.y = y_scaled

        # 预先构造“有效起点”：input 和 label 都必须 finite
        finite = np.isfinite(self.y)
        valid_starts = []
        max_start = len(self.y) - self.seq_len - self.pred_len
        for s in range(max_start + 1):
            if finite[s : s + self.seq_len].all() and finite[s + self.seq_len : s + self.seq_len + self.pred_len].all():
                # 可选：用 weight 筛样
                label_start_date = self.dates[s + self.seq_len]  # label 起点
                w = self.weights.get(label_start_date, 1.0)
                if w >= self.min_weight:
                    valid_starts.append(s)

        if len(valid_starts) == 0:
            raise ValueError("没有任何可用窗口（可能是 target 列缺失太多）。请确认 AURORA_TARGET_COL。")

        self.valid_starts = valid_starts

        # exog topk（仅用于文本，weather 可能 NaN 很多，所以用非空值）
        self.exog_cols = []
        if self.df_weather is not None:
            # 只挑数值列
            exog = [c for c in self.df_weather.columns if pd.api.types.is_numeric_dtype(self.df_weather[c])]
            # 和 y 做相关，取 abs corr topk
            y_s = pd.Series(self.y, index=self.df_y.index)
            corr_list = []
            for c in exog:
                s = pd.to_numeric(self.df_weather[c], errors="coerce")
                if s.notna().sum() < 10:
                    continue
                corr = y_s.corr(s)
                if pd.notna(corr):
                    corr_list.append((c, float(corr)))
            corr_list.sort(key=lambda x: abs(x[1]), reverse=True)
            self.exog_cols = [c for c, _ in corr_list[: max(1, self.topk_exog)]]

        print(f"[TeamB_Multimodal_Dataset] target_col={self.target}, len={len(self.y)}, samples={len(self.valid_starts)}, exog_topk={self.exog_cols}")

    # ---------- multimodal helpers ----------
    def _build_image_index(self, img_root: str) -> Dict[str, str]:
        idx = {}
        if not img_root or not os.path.isdir(img_root):
            return idx
        files = []
        for ext in ("png", "jpg", "jpeg", "webp"):
            files.extend(glob(os.path.join(img_root, f"**/*.{ext}"), recursive=True))
        pat = re.compile(r"(20\d{2}[01]\d[0-3]\d)")
        for fp in files:
            m = pat.search(os.path.basename(fp))
            if m:
                idx[m.group(1)] = fp
        print(f"[TeamB_Multimodal_Dataset] cloud_img indexed: {len(idx)} files from {img_root}")
        return idx

    def _tokenize(self, text: str) -> Dict[str, torch.Tensor]:
        return GLOBAL_TOKENIZER(
            text,
            padding="max_length",
            truncation=True,
            max_length=self.max_text_len,
            return_tensors="pt",
        )

    def _make_text(self, x_end: int) -> str:
        # x_end 是 input 窗口结束（label_start）
        label_start_date = self.dates[x_end]
        w = self.weights.get(label_start_date, 1.0)

        # 用 label_start 对应的天气（通常更符合“预测起点”的外生条件）
        dt = self.df_y.index[x_end]
        parts = []
        if self.df_weather is not None and len(self.exog_cols) > 0:
            row = self.df_weather.loc[dt] if dt in self.df_weather.index else None
            if row is not None:
                for c in self.exog_cols:
                    v = row.get(c, np.nan)
                    if pd.notna(v):
                        try:
                            parts.append(f"{c}={float(v):.3f}")
                        except Exception:
                            pass

        txt = f"region={self.region_name}; date={label_start_date}; target={self.target}; robust_weight={w:.3f}; " \
              f"weather: " + ", ".join(parts)
        return txt

    def _get_image(self, x_end: int) -> Image.Image:
        label_start_date = self.dates[x_end]
        fp = self.date2img.get(label_start_date)
        if fp and os.path.exists(fp):
            try:
                return Image.open(fp).convert("RGB")
            except Exception:
                return self.blank_img
        return self.blank_img

    # ---------- Dataset API ----------
    def __len__(self):
        return len(self.valid_starts)

    def __getitem__(self, idx: int):
        s = self.valid_starts[idx]
        x_begin = s
        x_end = s + self.seq_len
        y_begin = x_end
        y_end = y_begin + self.pred_len

        seq_x = self.y[x_begin:x_end]
        seq_y = self.y[y_begin:y_end]

        # 二次保险
        seq_x = np.nan_to_num(seq_x, nan=0.0, posinf=0.0, neginf=0.0).astype("float32")
        seq_y = np.nan_to_num(seq_y, nan=0.0, posinf=0.0, neginf=0.0).astype("float32")

        # text cache
        if idx not in self.text_cache:
            text = self._make_text(x_end=x_end)
            tok = self._tokenize(text)
            text_input_ids = tok["input_ids"].squeeze(0)
            text_attention_mask = tok["attention_mask"].squeeze(0)
            text_token_type_ids = tok.get("token_type_ids", torch.zeros_like(text_input_ids)).squeeze(0)
            self.text_cache[idx] = {
                "text_input_ids": text_input_ids,
                "text_attention_mask": text_attention_mask,
                "text_token_type_ids": text_token_type_ids,
            }

        img = self._get_image(x_end=x_end)

        weighted = {}  # POSITION_WEIGHT_ABLATION
        if os.getenv("AURORA_WEIGHTED_LOSS", "0") == "1":
            key = self.dates[x_end]
            if key not in self.weights:
                raise KeyError(f"Missing training weight for {key}")
            weighted["robust_weight"] = torch.tensor(self.weights[key], dtype=torch.float32)
        return {
            **weighted,
            "input_ids": torch.from_numpy(seq_x),
            "labels": torch.from_numpy(seq_y),
            "vision_ids": img,
            **self.text_cache[idx],
        }