# -*- coding: utf-8 -*-
from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Dict, List

import torch
import transformers
from torch.optim.lr_scheduler import LambdaLR
from transformers import get_scheduler


def aurora_multimodal_collator(features: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    关键：保留 vision_ids 为 Python list（PIL.Image），不要转 torch.tensor。
    其余字段（input_ids/labels/text_*）统一 stack 成 batch tensor。
    """
    if len(features) == 0:
        return {}

    batch: Dict[str, Any] = {}

    # vision_ids：保持 list
    if "vision_ids" in features[0]:
        batch["vision_ids"] = [f.get("vision_ids", None) for f in features]

    # 其他字段：stack / tensorize
    for k in features[0].keys():
        if k == "vision_ids":
            continue
        v0 = features[0][k]
        vals = [f[k] for f in features]

        if isinstance(v0, torch.Tensor):
            batch[k] = torch.stack(vals, dim=0)
        else:
            # 兜底：转 tensor（一般不会走到这里，因为我们 dataset 已经返回 torch.Tensor）
            batch[k] = torch.tensor(vals)

    return batch


class AuroraTrainer(transformers.Trainer):
    epsilon = 1e-8

    def __init__(self, *positional_args, **kwargs):
        # 如果外部没传 data_collator，就用我们的多模态 collator
        kwargs.setdefault("data_collator", aurora_multimodal_collator)
        super().__init__(*positional_args, **kwargs)

    def create_scheduler(self, num_training_steps: int, optimizer: torch.optim.Optimizer = None):
        optimizer = self.optimizer if optimizer is None else optimizer
        min_lr_ratio = self.args.min_learning_rate / self.args.learning_rate

        if self.lr_scheduler is None:
            if self.args.lr_scheduler_type == "cosine":
                self.lr_scheduler = get_cosine_schedule_with_warmup_min_lr(
                    optimizer=optimizer,
                    num_warmup_steps=self.args.get_warmup_steps(num_training_steps),
                    num_training_steps=num_training_steps,
                    min_lr_ratio=min_lr_ratio,
                )
            else:
                self.lr_scheduler = get_scheduler(
                    self.args.lr_scheduler_type,
                    optimizer=optimizer,
                    num_warmup_steps=self.args.get_warmup_steps(num_training_steps),
                    num_training_steps=num_training_steps,
                )
            self._created_lr_scheduler = True
        return self.lr_scheduler

    def _set_signature_columns_if_needed(self):
        # ✅ 必须包含 vision_ids，否则 remove_unused_columns=True 时会被裁掉
        self._signature_columns = [
            "robust_weight",  # POSITION_WEIGHT_ABLATION
            "input_ids",
            "labels",
            "vision_ids",
            "text_input_ids",
            "text_attention_mask",
            "text_token_type_ids",
        ]


@dataclass
class AuroraTrainingArguments(transformers.TrainingArguments):
    min_learning_rate: float = field(
        default=0, metadata={"help": "Minimum learning rate for cosine_schedule"}
    )


def _get_cosine_schedule_with_warmup_and_min_lr_lambda(
    current_step: int, *, num_warmup_steps: int, num_training_steps: int, num_cycles: float, min_lr_ratio: float
):
    if current_step < num_warmup_steps:
        return float(current_step) / float(max(1, num_warmup_steps))
    progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
    cosine_ratio = 0.5 * (1.0 + math.cos(math.pi * float(num_cycles) * 2.0 * progress))
    return max(min_lr_ratio, min_lr_ratio + (1 - min_lr_ratio) * cosine_ratio)


def get_cosine_schedule_with_warmup_min_lr(
    optimizer: torch.optim.Optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
    num_cycles: float = 0.5,
    min_lr_ratio: float = 0,
    last_epoch: int = -1,
):
    lr_lambda = partial(
        _get_cosine_schedule_with_warmup_and_min_lr_lambda,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=num_training_steps,
        num_cycles=num_cycles,
        min_lr_ratio=min_lr_ratio,
    )
    return LambdaLR(optimizer, lr_lambda, last_epoch)