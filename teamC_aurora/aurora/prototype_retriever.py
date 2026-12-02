# -*- coding: utf-8 -*-
from __future__ import annotations

import warnings
import torch
import torch.nn as nn

import random
import numpy as np

from .configuration_aurora import AuroraConfig
from .util_functions import sinusoidal_position_embedding, causal_attention_mask


class PrototypeRetriever(nn.Module):
    """
    作用：
    - 维护一组可学习/可初始化的 prototypes: [M, token_len]
    - 用 Retriever 预测每个未来步长的 prototype 分布 dist: [B, F, M]
    - dist @ prototypes -> synthetic_protos: [B, F, token_len]
    """

    def __init__(self, config: AuroraConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.num_prototypes = config.num_prototypes
        self.token_len = config.token_len

        # [M, token_len]
        self.prototypes = nn.Parameter(torch.empty(self.num_prototypes, self.token_len))

        # 初始化：一半周期波 + 一半趋势（你原来就是这个思路）
        num_cyclic = max(1, self.num_prototypes // 2)
        self._initialize_prototypes(num_cyclic)

        self.retriever = Retriever(config)

    # ---------- prototype 初始化 ----------
    def _generate_cyclic_prototypes(self) -> torch.Tensor:
        # 重要：避免 torch 的随机/标量在 meta device 上触发 .item() 报错
        wave_type = random.randint(0, 2)  # 0:sine, 1:cosine, 2:mixed
        freq = float(np.exp(np.random.randn() * 0.5 + np.log(0.1)))  # ~0.1-1.0
        phase = float(np.random.rand() * 2 * np.pi)
        amplitude = float(0.5 + np.random.rand())  # 0.5-1.5

        t = torch.linspace(0, 4 * np.pi, self.token_len, device="cpu", dtype=torch.float32)

        if wave_type == 0:
            prototype = amplitude * torch.sin(freq * t + phase)
        elif wave_type == 1:
            prototype = amplitude * torch.cos(freq * t + phase)
        else:
            freq2 = float(freq * (1.5 + np.random.rand()))
            prototype = amplitude * (torch.sin(freq * t + phase) + 0.5 * torch.cos(freq2 * t))

        return prototype

    def _generate_trend_prototypes(self) -> torch.Tensor:
        trend_functions = [
            lambda t, a, b: a * t + b,  # Linear
            lambda t, a, b: a * t ** 2 + b * t,  # Quadratic
            lambda t, a, b: a * t ** 3 + b * t ** 2,  # Cubic
            lambda t, a, b: a * torch.exp(b * t),  # Exponential
            lambda t, a, b: a * torch.log(torch.clamp(t + b + 2.0, min=1e-5)),  # Log
            lambda t, a, b: a * torch.tanh(b * t),  # Tanh
            lambda t, a, b: a * (t > 0).float() * t + b * (t <= 0).float() * t,  # Piecewise
        ]

        t = torch.linspace(-1, 1, self.token_len, device="cpu", dtype=torch.float32)
        func_idx = random.randint(0, len(trend_functions) - 1)

        if func_idx == 3:
            a = float(0.1 + np.random.rand() * 0.4)
            b = float(-0.5 + np.random.rand() * 1.0)
        else:
            a = float(0.5 + np.random.rand() * 1.5)
            b = float(-1 + np.random.rand() * 2)

        prototype = trend_functions[func_idx](t, a, b)
        prototype = prototype / (prototype.abs().max() + 1e-5)
        return prototype

    def _initialize_prototypes(self, num_cyclic: int):
        num_cyclic = min(num_cyclic, self.num_prototypes)
        num_trend = self.num_prototypes - num_cyclic

        # cyclic
        for i in range(num_cyclic):
            self.prototypes.data[i].copy_(self._generate_cyclic_prototypes())

        # trend
        trend_start = num_cyclic
        for i in range(num_trend):
            max_attempts = 50
            for _ in range(max_attempts):
                p = self._generate_trend_prototypes()
                if not torch.isnan(p).any():
                    self.prototypes.data[trend_start + i].copy_(p)
                    break
            else:
                warnings.warn(f"prototype init failed after {max_attempts} attempts; fill zeros")
                self.prototypes.data[trend_start + i] = torch.zeros(self.token_len)

    # ---------- forward ----------
    def forward(self, x: torch.Tensor, output_token_len: int) -> torch.Tensor:
        """
        x: [B, k, d]
        return synthetic_protos: [B, F, token_len]
        """
        dist = self.retriever(x, output_token_len)  # [B, F, M]
        synthetic_protos = torch.matmul(dist, self.prototypes)  # [B, F, token_len]

        # normalize（避免幅值漂移）
        mean = synthetic_protos.mean(dim=-1, keepdim=True).detach()
        std = synthetic_protos.std(dim=-1, keepdim=True).detach() + 1e-5
        synthetic_protos = (synthetic_protos - mean) / std
        return synthetic_protos


class Retriever(nn.Module):
    """
    用 transformer encoder+decoder 生成每个未来步 F 的 prototype 分布 dist:[B,F,M]
    """

    def __init__(self, config: AuroraConfig):
        super().__init__()
        self.hidden_size = config.hidden_size

        self.input_emb = nn.Sequential(
            nn.LayerNorm(config.hidden_size),
            nn.Linear(config.hidden_size, config.hidden_size),
        )

        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=config.hidden_size,
                nhead=config.num_attention_heads,
                dim_feedforward=config.intermediate_size,
                dropout=config.dropout_rate,
                batch_first=True,
            ),
            norm=nn.LayerNorm(config.hidden_size),
            num_layers=config.num_retriever_enc_layers,
        )

        self.decoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=config.hidden_size,
                nhead=config.num_attention_heads,
                dim_feedforward=config.intermediate_size,
                dropout=config.dropout_rate,
                batch_first=True,
            ),
            norm=nn.LayerNorm(config.hidden_size),
            num_layers=config.num_retriever_dec_layers,
        )

        self.head = nn.Sequential(
            nn.Linear(config.hidden_size, config.intermediate_size),
            nn.LayerNorm(config.intermediate_size),
            nn.SiLU(),
            nn.Dropout(config.dropout_rate),
            nn.Linear(config.intermediate_size, config.num_prototypes),
            nn.Softmax(dim=-1),
        )

    def forward(self, x: torch.Tensor, output_token_len: int) -> torch.Tensor:
        # x: [B,k,d]
        x_encoded = self.input_emb(x)

        enc_attn_mask = causal_attention_mask(x.shape[1]).to(x.device)
        enc_output = self.encoder(x_encoded, mask=enc_attn_mask.squeeze(0).squeeze(0))  # [B,k,d]

        # 只取最后 token 作为上下文种子
        enc_output = enc_output[:, -1:, :]  # [B,1,d]
        dec = enc_output.repeat(1, output_token_len, 1)  # [B,F,d]

        pos_embeds = sinusoidal_position_embedding(
            batch_size=dec.shape[0],
            num_heads=1,
            max_len=output_token_len,
            output_dim=self.hidden_size,
            device=dec.device,
        ).squeeze(1)  # [B,F,d]

        embeds = dec + pos_embeds

        dec_attn_mask = causal_attention_mask(output_token_len).to(x.device)
        dec_output = self.decoder(embeds, mask=dec_attn_mask.squeeze(0).squeeze(0))  # [B,F,d]

        dist = self.head(dec_output)  # [B,F,M]
        return dist