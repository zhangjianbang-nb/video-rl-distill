"""TinyVideoDenoiser：玩具级 3D 视频去噪器（flow matching 速度预测）。

结构：正弦时间嵌入 + 条件嵌入 → 3D CNN 编解码（残差块 + GroupNorm + 加性条件注入）。
参数量约 0.3–0.5M，CPU/MPS 都能快速训练，用于验证 RL/蒸馏管线本身。
接口与真实视频扩散模型（Wan/HunyuanVideo 的 DiT/UNet）一致：
    forward(x, t, cond) -> velocity，x: (B, T, C, H, W), t: (B,), cond: (B, K)
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
    """正弦位置嵌入（Stable Diffusion 风格）。t: (B,) -> (B, dim)。"""
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = t[:, None].float() * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


class ResBlock3D(nn.Module):
    """残差块：cond/t 嵌入以加性偏置注入（FiLM 的加性项，玩具级简化）。"""

    def __init__(self, channels: int, emb_channels: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, channels)
        self.conv1 = nn.Conv3d(channels, channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, channels)
        self.conv2 = nn.Conv3d(channels, channels, 3, padding=1)
        self.emb_proj = nn.Linear(emb_channels, channels)

    def forward(self, h: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        bias = self.emb_proj(emb)[:, :, None, None, None]  # (B, C, 1, 1, 1)
        identity = h
        h = F.silu(self.norm1(h)) + bias
        h = self.conv2(F.silu(self.norm2(self.conv1(h))))
        return identity + h


class DownBlock(nn.Module):
    def __init__(self, ch_in: int, ch_out: int, emb_channels: int):
        super().__init__()
        self.res = ResBlock3D(ch_in, emb_channels)
        self.down = nn.Conv3d(ch_in, ch_out, 3, stride=2, padding=1)

    def forward(self, h: torch.Tensor, emb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.res(h, emb)
        return self.down(h), h  # (下采样特征, skip 特征)


class UpBlock(nn.Module):
    def __init__(self, ch_in: int, ch_skip: int, ch_out: int, emb_channels: int):
        super().__init__()
        self.up = nn.Conv3d(ch_in, ch_out, 3, padding=1)
        self.res = ResBlock3D(ch_out, emb_channels)

    def forward(self, h: torch.Tensor, skip: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        h = F.interpolate(h, scale_factor=2, mode="trilinear", align_corners=False)
        h = self.up(h) + skip
        return self.res(h, emb)


class TinyVideoDenoiser(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        model_channels: int = 32,
        channel_mults: tuple[int, ...] = (1, 2, 4),
        cond_dim: int = 7,
    ):
        super().__init__()
        self.model_channels = model_channels
        emb_dim = model_channels * 4
        self.time_emb = nn.Sequential(nn.Linear(emb_dim, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim))
        self.cond_emb = nn.Linear(cond_dim, emb_dim)
        self.cond_proj = nn.Linear(emb_dim, emb_dim)

        chs = [model_channels * m for m in channel_mults]
        self.conv_in = nn.Conv3d(in_channels, chs[0], 3, padding=1)
        self.downs = nn.ModuleList(DownBlock(chs[i], chs[i + 1], emb_dim) for i in range(len(chs) - 1))
        self.mid = nn.ModuleList([ResBlock3D(chs[-1], emb_dim), ResBlock3D(chs[-1], emb_dim)])
        # 上采样镜像：chs[-1] -> ... -> chs[0]，skip 通道依次为 chs[-2], ..., chs[0]
        self.ups = nn.ModuleList(
            UpBlock(chs[len(chs) - 1 - i], chs[len(chs) - 2 - i], chs[len(chs) - 2 - i], emb_dim)
            for i in range(len(chs) - 1)
        )
        self.norm_out = nn.GroupNorm(8, chs[0])
        self.conv_out = nn.Conv3d(chs[0], in_channels, 3, padding=1)

    def forward(self, x: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        emb = self.time_emb(timestep_embedding(t, self.model_channels * 4)) + self.cond_proj(self.cond_emb(cond))
        h = x.permute(0, 2, 1, 3, 4)  # (B, T, C, H, W) -> (B, C, T, H, W)，Conv3d 通道在 dim=1
        h = self.conv_in(h)
        skips = []
        for down in self.downs:
            h, skip = down(h, emb)
            skips.append(skip)
        for mid in self.mid:
            h = mid(h, emb)
        for i, up in enumerate(self.ups):
            h = up(h, skips[len(skips) - 1 - i], emb)
        out = self.conv_out(F.silu(self.norm_out(h)))
        return out.permute(0, 2, 1, 3, 4)  # -> (B, T, C, H, W)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
