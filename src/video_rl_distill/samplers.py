"""ODE / SDE 采样器（flow matching）。

- sample_ode:      确定性 Euler 积分（蒸馏/推理用，可带梯度）
- sample_sde:      加噪 SDE（RL rollout 用）。每步记录高斯策略的 log-prob，
                   供 Flow-GRPO 计算重要性比率与 KL（DDPO/Flow-GRPO 实践）。

SDE 形式：x_{t+dt} = x_t + dt * v(x_t, t) + sigma_t * z，sigma_t = noise_scale * sqrt(|dt|)
logp     = -||x_{t+dt} - mean||^2 / (2 sigma_t^2) - D/2 * log(2 pi sigma_t^2)
"""
from __future__ import annotations

import math

import torch


def _schedule(steps: int, device: torch.device) -> torch.Tensor:
    return torch.linspace(1.0, 0.0, steps + 1, device=device)


def gaussian_logp(x: torch.Tensor, mean: torch.Tensor, sigma: float) -> torch.Tensor:
    """高斯策略 log-prob：log N(x; mean, sigma^2 I)，逐样本求和。x/mean: (B, T, C, H, W)。"""
    d = x[0].numel()
    log_const = -0.5 * d * math.log(2 * math.pi)
    return -((x - mean) ** 2).sum(dim=(1, 2, 3, 4)) / (2 * sigma ** 2) + log_const - d * math.log(sigma)


@torch.no_grad()
def sample_ode(model: torch.nn.Module, x1: torch.Tensor, cond: torch.Tensor, steps: int, generator: torch.Generator | None = None) -> torch.Tensor:
    """确定性 ODE 采样（不保留梯度）。x1: 初始噪声 (B, T, C, H,W)。"""
    ts = _schedule(steps, x1.device)
    x = x1
    for i in range(steps):
        t = ts[i].expand(x.shape[0])
        v = model(x, t, cond)
        x = x + (ts[i + 1] - ts[i]) * v
    return x


def sample_ode_grad(model: torch.nn.Module, x1: torch.Tensor, cond: torch.Tensor, steps: int) -> torch.Tensor:
    """可微 ODE 采样（DMD 学生少步生成用，梯度穿过整个采样链）。"""
    ts = _schedule(steps, x1.device)
    x = x1
    for i in range(steps):
        t = ts[i].expand(x.shape[0])
        v = model(x, t, cond)
        x = x + (ts[i + 1] - ts[i]) * v
    return x


def sample_sde(
    model: torch.nn.Module,
    x1: torch.Tensor,
    cond: torch.Tensor,
    steps: int,
    noise_scale: float = 1.0,
    generator: torch.Generator | None = None,
    return_logprobs: bool = False,
):
    """SDE 采样。return_logprobs=True 时返回 (x0, records)，
    records[i] = (x_t, t, sigma, x_next, logp_old)，供 GRPO 重算比率/KL。"""
    ts = _schedule(steps, x1.device)
    x = x1
    records = []
    for i in range(steps):
        t = ts[i].expand(x.shape[0])
        dt = ts[i + 1] - ts[i]  # 负值
        with torch.no_grad():
            v = model(x, t, cond)
        mean = x + dt * v
        sigma = noise_scale * math.sqrt(abs(dt.item()))
        z = torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=generator)
        x_next = mean + sigma * z
        if return_logprobs:
            logp = gaussian_logp(x_next, mean, sigma)
            records.append((x, ts[i].item(), dt.item(), sigma, x_next, logp))
        x = x_next
    if return_logprobs:
        return x, records
    return x
