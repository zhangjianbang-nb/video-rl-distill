"""Rectified flow（流匹配）核心数学，约定与 Wan / HunyuanVideo / LTX 等现代视频模型一致。

前向插值:   x_t = (1 - t) * x0 + t * x1,   t ∈ (0, 1),  x1 ~ N(0, I)
速度目标:   v* = x1 - x0 = dx_t/dt
采样:       从 t=1 的纯噪声沿 v 积分到 t=0（ODE Euler / SDE 加噪）

派生关系（DMD 蒸馏用到，推导见 docs/REPORT.md 附录）：
    E[x0 | x_t]      = x_t - t * v(x_t, t)
    score(x_t)       = ∇ log p_t(x_t) = -(x_t + (1 - t) * v(x_t, t)) / t
    DMD 梯度信号     = w(t) * (v_real - v_fake),  w(t) = (1-t)/t（standard 基线）
                              或 (1-t)^2/t（squared 消融，见 dmd_weight 与 REPORT §4.2/§4.5）
"""
from __future__ import annotations

import torch


def sample_t(
    batch: int,
    device: torch.device,
    dtype: torch.dtype,
    distribution: str = "logit-normal",
    min_t: float = 0.0,
    max_t: float = 1.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """采样训练时间步 t ∈ (min_t, max_t)。logit-normal 为 SD3/流匹配常用分布。"""
    if distribution == "uniform":
        u = torch.rand(batch, device=device, dtype=dtype, generator=generator)
    elif distribution == "logit-normal":
        u = torch.randn(batch, device=device, dtype=dtype, generator=generator)
        t = torch.sigmoid(u)
        return min_t + (max_t - min_t) * t
    else:
        raise ValueError(f"unknown t distribution: {distribution}")
    return min_t + (max_t - min_t) * u


def interpolate(x0: torch.Tensor, x1: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """x_t = (1 - t) * x0 + t * x1；t 形状 (B,)，自动广播到 (B, T, C, H, W)。"""
    tt = t.view(-1, *([1] * (x0.dim() - 1))).to(x0.dtype)
    return (1.0 - tt) * x0 + tt * x1


def velocity_target(x0: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
    """速度回归目标 v* = x1 - x0。"""
    return x1 - x0


def fm_loss(
    model: torch.nn.Module,
    x0: torch.Tensor,
    cond: torch.Tensor,
    t_distribution: str = "logit-normal",
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """标准流匹配损失：E_{t,x0,ε} || v_θ(x_t, t, c) - (ε - x0) ||²。返回 (loss, t)。"""
    device, dtype = x0.device, x0.dtype
    batch = x0.shape[0]
    t = sample_t(batch, device, dtype, t_distribution, generator=generator)
    x1 = torch.randn_like(x0, generator=generator)
    x_t = interpolate(x0, x1, t)
    pred = model(x_t, t, cond)
    target = velocity_target(x0, x1)
    loss = torch.nn.functional.mse_loss(pred, target)
    return loss, t


def x0_from_velocity(x_t: torch.Tensor, v: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """由速度反推干净样本估计：x̂0 = x_t - t * v。"""
    tt = t.view(-1, *([1] * (x_t.dim() - 1))).to(x_t.dtype)
    return x_t - tt * v


def score_from_velocity(x_t: torch.Tensor, v: torch.Tensor, t: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """score(x_t) = -(x_t + (1 - t) * v) / t（由本框架的流匹配约定推导，见模块 docstring）。"""
    tt = t.view(-1, *([1] * (x_t.dim() - 1))).to(x_t.dtype)
    return -(x_t + (1.0 - tt) * v) / tt.clamp_min(eps)


def dmd_weight(t: torch.Tensor, mode: str = "standard", min_w: float = 1e-2, max_w: float = 1e3) -> torch.Tensor:
    """DMD 梯度信号权重 w(t)，截断防止 t→0 发散。

    standard: w = (1-t)/t —— DMD 原文 score 差经 RF 恒等式
              s_real - s_fake = -(1-t)/t · (v_real - v_fake) 直接转换的系数
              （ChatGPT 外部评审 2026-12-23 确认的标准形式，作基线）。
    squared:  w = (1-t)^2/t —— 等价于 score 空间额外乘 (1-t) 重加权（高噪声端压得更低）；
              非 DMD 标准系数，仅作消融选项（评审意见：先跑标准基线，平方权重独立消融）。
    """
    tt = t.view(-1, *([1] * (t.dim() - 1))).to(t.dtype) if t.dim() > 1 else t
    base = (1.0 - tt) if mode == "standard" else (1.0 - tt) ** 2
    w = base / tt.clamp_min(1e-4)
    return w.clamp(min_w, max_w)


def make_timesteps(steps: int, device: torch.device) -> torch.Tensor:
    """采样时间表：[1, 1 - 1/steps, ..., 1/steps]，长度 steps（不含终点 0）。"""
    return torch.linspace(1.0, 0.0, steps + 1, device=device)[:-1]
