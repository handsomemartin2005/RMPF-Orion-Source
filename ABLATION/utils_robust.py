from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import pandas as pd


@dataclass
class RobustWeightLookup:
    mapping: Dict[str, float]
    key_col: str = "label_start"
    value_col: str = "weight"
    default_weight: float = 1.0

    def get(self, key) -> float:
        if key is None:
            return self.default_weight
        k = pd.to_datetime(key).strftime("%Y-%m-%d")
        return float(self.mapping.get(k, self.default_weight))



def load_robust_lookup(
    robust_csv: str | Path,
    key_col: str = "label_start",
    value_col: str = "weight",
    default_weight: float = 1.0,
) -> RobustWeightLookup:
    df = pd.read_csv(robust_csv)
    if key_col not in df.columns:
        raise KeyError(f"robust key 列不存在: {key_col}; 当前列={list(df.columns)}")
    if value_col not in df.columns:
        raise KeyError(f"robust value 列不存在: {value_col}; 当前列={list(df.columns)}")

    tmp = df[[key_col, value_col]].copy()
    tmp[key_col] = pd.to_datetime(tmp[key_col]).dt.strftime("%Y-%m-%d")
    tmp[value_col] = pd.to_numeric(tmp[value_col], errors="coerce").fillna(default_weight)

    mapping = dict(zip(tmp[key_col], tmp[value_col]))
    return RobustWeightLookup(
        mapping=mapping,
        key_col=key_col,
        value_col=value_col,
        default_weight=default_weight,
    )



def attach_weight_to_sample(sample: dict, lookup: Optional[RobustWeightLookup], align_date) -> dict:
    if lookup is None:
        sample["robust_weight"] = 1.0
        return sample

    sample["robust_weight"] = lookup.get(align_date)
    return sample
