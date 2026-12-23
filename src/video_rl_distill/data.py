"""程序化玩具视频数据（Moving-Blobs 风格）：可复现、离线、CPU 友好。

每个 clip 的条件向量 c = [palette one-hot(P), speed_norm, cosθ, sinθ]，
像素范围 [-1, 1]，形状 (B, T, 3, H, W)。

奖励标定：speed_norm 与「实测运动幅度」、palette 与「实测平均颜色」的映射
在初始化时用固定种子实测一次（MOTION_GAIN / PALETTE_TARGET），保证
motion_match / color_match 奖励有明确物理语义且可复现。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

# 调色板：每个 palette 是一组 RGB 颜色（[-1, 1] 区间）
PALETTES: list[tuple[tuple[float, float, float], ...]] = [
    ((0.9, 0.2, 0.2), (0.2, 0.9, 0.3)),          # 红/绿
    ((0.2, 0.3, 0.9), (0.9, 0.8, 0.2)),          # 蓝/黄
    ((0.9, 0.5, 0.1), (0.6, 0.2, 0.8)),          # 橙/紫
    ((0.1, 0.8, 0.8), (0.9, 0.9, 0.9)),          # 青/白
]


@dataclass
class ToyDataConfig:
    T: int = 8            # 帧数
    H: int = 32           # 高
    W: int = 32           # 宽
    n_blobs: int = 2      # 每个 clip 的光斑数
    blob_sigma: float = 0.10   # 光斑半径（归一化坐标）
    speed_min: float = 0.05    # speed_norm 范围（每帧位移，归一化）
    speed_max: float = 0.35
    n_palettes: int = 4


class ToyVideoDataset:
    """无限采样玩具视频。render() 为纯函数，sample_batch() 返回 (x0, cond, meta)。"""

    def __init__(self, cfg: ToyDataConfig | None = None, seed: int = 1234):
        self.cfg = cfg or ToyDataConfig()
        self.seed = seed
        self._calibrated = False
        # 标定常数（初始化时实测）
        self.motion_gain: float = 1.0        # 实测运动幅度 / speed_norm
        self.palette_target: torch.Tensor = torch.zeros(self.cfg.n_palettes, 3)

    # ---------- 条件与渲染 ----------
    def sample_conditions(self, batch: int, device: torch.device, generator: torch.Generator | None = None) -> tuple[torch.Tensor, dict]:
        """采样条件向量与渲染参数。cond: (B, K)；meta 含渲染所需参数。"""
        c = self.cfg
        K = c.n_palettes + 3
        pal = torch.randint(0, c.n_palettes, (batch,), device=device, generator=generator)
        speed = torch.rand(batch, device=device, dtype=torch.float32, generator=generator)
        speed = c.speed_min + (c.speed_max - c.speed_min) * speed
        angle = torch.rand(batch, device=device, dtype=torch.float32, generator=generator) * 2 * math.pi
        onehot = torch.zeros(batch, c.n_palettes, device=device)
        onehot.scatter_(1, pal.unsqueeze(1), 1.0)
        cond = torch.cat([onehot, speed.unsqueeze(1), angle.cos().unsqueeze(1), angle.sin().unsqueeze(1)], dim=1)

        centers = torch.rand(batch, c.n_blobs, 2, device=device, generator=generator) * 0.6 + 0.2
        colors = torch.stack([
            torch.tensor([PALETTES[p][k] for p in pal.tolist()], device=device, dtype=torch.float32)
            for k in range(c.n_blobs)
        ], dim=1)  # (B, K, 3)
        vel = torch.stack([angle.cos(), angle.sin()], dim=1)  # (B, 2)
        vel = (vel * speed.view(-1, 1)).unsqueeze(1)  # (B, 1, 2)，与 centers (B, K, 2) 广播
        return cond, {"pal": pal, "speed": speed, "vel": vel, "centers": centers, "colors": colors}

    def render(self, meta: dict) -> torch.Tensor:
        """把渲染参数渲染成视频 (B, T, 3, H, W) ∈ [-1, 1]。纯 torch 实现，可向量化。"""
        c = self.cfg
        B = meta["centers"].shape[0]
        device = meta["centers"].device
        ys = (torch.arange(c.H, device=device, dtype=torch.float32) + 0.5) / c.H  # (H,)
        xs = (torch.arange(c.W, device=device, dtype=torch.float32) + 0.5) / c.W
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")  # (H, W)
        out = torch.zeros(B, c.T, 3, c.H, c.W, device=device)
        sig2 = 2 * c.blob_sigma ** 2
        for t in range(c.T):
            frac = t / max(c.T - 1, 1)
            pos = meta["centers"] + meta["vel"] * frac  # (B, K, 2)
            dy = gy.unsqueeze(0).unsqueeze(0) - pos[..., 0].unsqueeze(-1).unsqueeze(-1)  # (B,K,H,W)
            dx = gx.unsqueeze(0).unsqueeze(0) - pos[..., 1].unsqueeze(-1).unsqueeze(-1)
            blob = torch.exp(-(dy * dy + dx * dx) / sig2)  # (B, K, H, W)
            # 颜色加权：(B,K,3) x (B,K,H,W) -> (B,3,H,W)
            frame = torch.einsum("bkc,bkhw->bchw", meta["colors"], blob)
            out[:, t] = frame
        return (out * 2.0 - 1.0).clamp(-1, 1)

    # ---------- 标定 ----------
    def calibrate(self, device: torch.device) -> None:
        """实测 motion_gain 与 palette_target（固定种子，可复现）。"""
        if self._calibrated:
            return
        gen = torch.Generator().manual_seed(self.seed)
        conds, meta = self.sample_conditions(64, device, gen)
        x0 = self.render(meta)
        motion = motion_magnitude(x0).mean().item()
        mean_speed = meta["speed"].mean().item()
        self.motion_gain = motion / max(mean_speed, 1e-6)
        # 每个 palette 的实测光斑区域平均颜色（渲染该 palette 的 clip 取均值）
        colors_meas = blob_mean_color(x0)
        for p in range(self.cfg.n_palettes):
            mask = conds[:, p] > 0.5
            if mask.any():
                self.palette_target[p] = colors_meas[mask].mean(dim=0)
        self._calibrated = True

    def sample_batch(self, batch: int, device: torch.device, generator: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        self.calibrate(device)
        cond, meta = self.sample_conditions(batch, device, generator)
        x0 = self.render(meta)
        return x0, cond


# ---------- 奖励用的基础测量（与 rewards.py 共享定义） ----------
def motion_magnitude(x: torch.Tensor) -> torch.Tensor:
    """相邻帧平均绝对差（每样本一个标量）：x (B,T,C,H,W) -> (B,)。"""
    diff = (x[:, 1:] - x[:, :-1]).abs().mean(dim=(2, 3, 4))  # (B, T-1)
    return diff.mean(dim=1)


def mean_color(x: torch.Tensor) -> torch.Tensor:
    """每样本平均颜色 (B, 3)。"""
    return x.mean(dim=(0, 2, 3, 4))


def blob_mean_color(x: torch.Tensor) -> torch.Tensor:
    """光斑区域（非背景像素）的平均颜色 (B, 3)。背景 ≈ -1，阈值 0.3 取光斑及其光晕。"""
    mag = (x + 1.0).amax(dim=2)                       # (B, T, H, W)
    mask = (mag > 0.3).to(x.dtype)                    # 非背景
    num = (x * mask.unsqueeze(2)).sum(dim=(1, 3, 4))  # (B, C)
    den = mask.sum(dim=(1, 2, 3)).clamp_min(1.0)      # (B,)
    return num / den.unsqueeze(1)


def make_eval_set(n: int = 32, cfg: ToyDataConfig | None = None, seed: int = 999) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """固定评估集（条件 + 真值视频），用于训练前后对比。"""
    ds = ToyVideoDataset(cfg, seed=seed)
    gen = torch.Generator().manual_seed(seed)
    device = torch.device("cpu")
    ds.calibrate(device)
    cond, meta = ds.sample_conditions(n, device, gen)
    x0 = ds.render(meta)
    return x0, cond, meta
