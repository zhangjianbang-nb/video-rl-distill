"""奖励函数：全部基于生成视频本身计算（无外部模型依赖），可插拔组合。

组件（都有明确物理语义；防 reward hacking 的权衡见 README）：
  motion_match : -|实测运动幅度 - 指令速度|          （速度跟随）
  color_match  : -L1(光斑区域平均颜色 - palette 目标) （调色板跟随）
  smoothness   : -时间二阶差分（时间相干性）
  sharpness    : +拉普拉斯方差（空间锐度，默认小权重）

CompositeReward 在初始化时用固定种子的真值 batch 自标定各分量尺度（std），
使各分量归一到 O(1) 量级后加权和；权重可配。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .data import ToyVideoDataset, blob_mean_color, motion_magnitude


@dataclass
class RewardConfig:
    w_motion: float = 1.0
    w_color: float = 1.0
    w_smooth: float = 0.5
    w_sharp: float = 0.2


def laplacian_variance(x: torch.Tensor) -> torch.Tensor:
    """每样本空间锐度：拉普拉斯响应的方差（帧间取均值）。x: (B,T,C,H,W) -> (B,)。"""
    c = x[..., 1:-1, 1:-1]
    lap = x[..., :-2, 1:-1] + x[..., 2:, 1:-1] + x[..., 1:-1, :-2] + x[..., 1:-1, 2:] - 4.0 * c
    return lap.var(dim=(2, 3, 4)).mean(dim=1)  # (B,)


def temporal_jerk(x: torch.Tensor) -> torch.Tensor:
    """时间二阶差分幅度（越大越抖）。x: (B,T,C,H,W) -> (B,)。"""
    d2 = x[:, 2:] - 2.0 * x[:, 1:-1] + x[:, :-2]
    return d2.abs().mean(dim=(1, 2, 3, 4))


class CompositeReward:
    """组合奖励。cond 布局：[palette one-hot(P), speed_norm, cosθ, sinθ]。"""

    def __init__(self, dataset: ToyVideoDataset, cfg: RewardConfig | None = None, calib_seed: int = 777):
        self.ds = dataset
        self.cfg = cfg or RewardConfig()
        # 自标定：真值 batch 上各分量的 std 作为尺度
        gen = torch.Generator().manual_seed(calib_seed)
        x0, cond = dataset.sample_batch(32, torch.device("cpu"), gen)
        comps = self._raw_components(x0, cond)
        self.means = {k: v.mean() for k, v in comps.items()}
        self.scales = {k: v.std().clamp_min(1e-3) for k, v in comps.items()}

    def _raw_components(self, x: torch.Tensor, cond: torch.Tensor) -> dict[str, torch.Tensor]:
        """未加权的原始分量（自标定与打分共用）。"""
        comps: dict[str, torch.Tensor] = {}
        # 速度跟随：指令速度（speed_norm * motion_gain）vs 实测运动幅度
        speed_cmd = cond[:, 4]
        target_motion = speed_cmd * self.ds.motion_gain
        comps["motion"] = -(motion_magnitude(x) - target_motion).abs()
        # 调色板跟随：光斑区域平均颜色 vs palette 目标颜色
        pal_idx = cond[:, : self.ds.cfg.n_palettes].argmax(dim=1)
        target_color = self.ds.palette_target[pal_idx]
        comps["color"] = -(blob_mean_color(x) - target_color).abs().mean(dim=1)
        # 时间相干性
        comps["smooth"] = -temporal_jerk(x)
        # 空间锐度
        comps["sharp"] = laplacian_variance(x)
        return comps

    def _components(self, x: torch.Tensor, cond: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        comps = self._raw_components(x, cond)
        # z-score（相对真值标定分布中心化）+ tanh 软截断 ±3σ：奖励有界防 reward hacking
        # （硬截断在饱和区梯度死掉：初始模型全分量越界时组内奖励恒等 → 优势恒 0 → RL 学不动；
        #   tanh 软截断保留平滑非零梯度，同时 |r| <= 3Σw）
        z = {k: 3.0 * torch.tanh((comps[k] - self.means[k]) / (3.0 * self.scales[k])) for k in comps}
        total = (
            self.cfg.w_motion * z["motion"]
            + self.cfg.w_color * z["color"]
            + self.cfg.w_smooth * z["smooth"]
            + self.cfg.w_sharp * z["sharp"]
        )
        return total, comps

    def __call__(self, x: torch.Tensor, cond: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        return self._components(x, cond)
