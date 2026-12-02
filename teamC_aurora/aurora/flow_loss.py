import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .util_functions import resample


class FlowLoss(nn.Module):
    """Flow Loss"""

    def __init__(self, target_channels, z_channels, depth, width, num_sampling_steps):
        super(FlowLoss, self).__init__()
        self.in_channels = target_channels
        self.net = SimpleMLPAdaLN(
            in_channels=target_channels,
            model_channels=width,
            out_channels=target_channels,
            z_channels=z_channels,
            num_res_blocks=depth
        )
        self.num_sampling_steps = num_sampling_steps

    def forward(self, target, z, prototype=None, mask=None, eps=1e6):
        """Stable flow loss.
        target: [B, C], z: [B, D], prototype(optional): [B, C]
        mask(optional): [C] or [1,C] or [B,C]
        """
        noise = torch.randn_like(target)
        t = torch.rand(target.shape[0], device=target.device)

        if prototype is not None:
            noised_target = t[:, None] * target + (1 - t[:, None]) * (prototype + noise)
        else:
            noised_target = t[:, None] * target + (1 - t[:, None]) * noise

        predict_v = self.net(noised_target, t * 1000, z)

        loss_mat = (predict_v - target) ** 2  # [B, C]

        if mask is not None:
            if mask.dim() == 1:
                mask = mask.unsqueeze(0)
            if mask.shape[0] == 1 and loss_mat.shape[0] > 1:
                mask = mask.repeat(loss_mat.shape[0], 1)
            mask = mask.to(loss_mat.device).float()
            denom = mask.sum(dim=-1).clamp_min(1e-8)
            loss_vec = (loss_mat * mask).sum(dim=-1) / denom  # [B]
        else:
            loss_vec = loss_mat.mean(dim=-1)  # [B]

        loss_vec = torch.nan_to_num(loss_vec, nan=0.0, posinf=eps, neginf=eps)

        # robust filter with safe fallback (avoid 0/0)
        value_mask = loss_vec < eps
        if value_mask.any():
            loss = loss_vec[value_mask].mean()
        else:
            loss = loss_vec.mean()

        loss = torch.nan_to_num(loss, nan=0.0, posinf=eps, neginf=eps)
        return loss

    def sample(self, z, prototype=None, num_samples=1, inference_token_len=48):
        z = z.repeat(num_samples, 1)
        noise = torch.randn(z.shape[0], self.in_channels).to(z.device)
        if prototype is not None:
            prototype = prototype.repeat(num_samples, 1)
            start_point = noise + prototype
            x = noise + prototype
        else:
            start_point = noise
            x = noise
        dt = 1.0 / self.num_sampling_steps
        for i in range(self.num_sampling_steps):
            t = (torch.ones((x.shape[0])) * i /
                 self.num_sampling_steps).to(x.device)
            pred = self.net(x, t * 1000, z)
            x = x + (pred - start_point) * dt

        if not self.training:
            old_weight = torch.eye(self.in_channels).to(x.device)
            new_weight = resample(old_weight, inference_token_len).T
            x = F.linear(x, new_weight)
            x = x.reshape(num_samples, -1, inference_token_len).transpose(0, 1)
            return x

        x = x.reshape(num_samples, -1, self.in_channels).transpose(0, 1)
        return x


def modulate(x, shift, scale):
    return x * (1 + scale) + shift


class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """

    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32, device=t.device) / half
        )
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb


class SimpleMLPAdaLN(nn.Module):
    def __init__(self, in_channels, model_channels, out_channels, z_channels, num_res_blocks=1):
        super().__init__()
        self.time_embed = TimestepEmbedder(model_channels)
        self.z_proj = nn.Sequential(
            nn.Linear(z_channels, model_channels),
            nn.SiLU(),
            nn.Linear(model_channels, model_channels),
        )

        self.in_proj = nn.Linear(in_channels, model_channels)
        self.blocks = nn.ModuleList([ResBlock(model_channels) for _ in range(num_res_blocks)])
        self.out_proj = nn.Linear(model_channels, out_channels)

    def forward(self, x, t, z):
        t_emb = self.time_embed(t)
        z_emb = self.z_proj(z)
        h = self.in_proj(x)
        for blk in self.blocks:
            h = blk(h, t_emb, z_emb)
        return self.out_proj(h)


class ResBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm1 = nn.LayerNorm(channels)
        self.fc1 = nn.Linear(channels, channels)
        self.norm2 = nn.LayerNorm(channels)
        self.fc2 = nn.Linear(channels, channels)

        self.ada = nn.Sequential(
            nn.SiLU(),
            nn.Linear(channels * 2, channels * 2),
        )

    def forward(self, x, t_emb, z_emb):
        cond = torch.cat([t_emb, z_emb], dim=-1)
        shift, scale = self.ada(cond).chunk(2, dim=-1)

        h = modulate(self.norm1(x), shift, scale)
        h = F.silu(self.fc1(h))
        h = self.fc2(modulate(self.norm2(h), shift, scale))
        return x + h