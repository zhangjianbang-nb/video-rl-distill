"""评估与可视化：固定评估集上的指标（条件跟随误差 + 奖励分量）+ 样本网格 PNG / GIF。"""
from __future__ import annotations

import os

import numpy as np
import torch
from PIL import Image

from .data import ToyVideoDataset, blob_mean_color, motion_magnitude
from .rewards import CompositeReward, laplacian_variance, temporal_jerk
from .samplers import sample_ode


def make_eval_conds(ds: ToyVideoDataset, n: int = 16, seed: int = 999):
    """固定评估条件（可复现）。"""
    gen = torch.Generator().manual_seed(seed)
    cond, meta = ds.sample_conditions(n, torch.device("cpu"), gen)
    return cond, meta


@torch.no_grad()
def generate(model, ds: ToyVideoDataset, cond: torch.Tensor, steps: int, device: torch.device, seed: int = 123) -> torch.Tensor:
    """用 ODE 采样器生成视频（教师/RL 模型用多步；蒸馏学生用少步）。"""
    gen = torch.Generator().manual_seed(seed)
    z = torch.randn(cond.shape[0], ds.cfg.T, 3, ds.cfg.H, ds.cfg.W, generator=gen).to(device)
    return sample_ode(model, z, cond.to(device), steps).cpu()


def evaluate(model, ds: ToyVideoDataset, reward: CompositeReward, cond: torch.Tensor, steps: int, device: torch.device, label: str = "") -> dict:
    """在评估条件上生成并计算指标。返回 dict（含各奖励分量与条件跟随误差）。"""
    model.eval()
    x0 = generate(model, ds, cond, steps, device)
    P = ds.cfg.n_palettes
    speed_cmd = cond[:, 4] * ds.motion_gain
    motion_err = (motion_magnitude(x0) - speed_cmd).abs().mean().item()
    pal_idx = cond[:, :P].argmax(dim=1)
    color_err = (blob_mean_color(x0) - ds.palette_target[pal_idx]).abs().mean().item()
    jerk = temporal_jerk(x0).mean().item()
    sharp = laplacian_variance(x0).mean().item()
    total, comps = reward(x0, cond)
    return {
        "label": label,
        "steps": steps,
        "motion_err": motion_err,
        "color_err": color_err,
        "jerk": jerk,
        "sharp": sharp,
        "reward": total.mean().item(),
        "reward_motion": comps["motion"].mean().item(),
        "reward_color": comps["color"].mean().item(),
        "reward_smooth": comps["smooth"].mean().item(),
        "reward_sharp": comps["sharp"].mean().item(),
    }


def save_grid(x0: torch.Tensor, path: str, n: int = 8) -> str:
    """样本网格 PNG：行 = 样本，列 = 帧。x0: (B, T, C, H, W) ∈ [-1, 1]。"""
    n = min(n, x0.shape[0])
    imgs = ((x0[:n] + 1) / 2 * 255).clamp(0, 255).to(torch.uint8).permute(0, 1, 3, 4, 2).numpy()
    n_s, T, H, W = imgs.shape[0], imgs.shape[1], imgs.shape[2], imgs.shape[3]
    grid = np.zeros((n_s * H, T * W, 3), np.uint8)
    for i in range(n_s):
        for t in range(T):
            grid[i * H:(i + 1) * H, t * W:(t + 1) * W] = imgs[i, t]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(grid).save(path)
    return path


def save_gif(x0: torch.Tensor, path: str, idx: int = 0, fps: int = 6) -> str:
    """单个样本 GIF（imageio 写盘）。"""
    import imageio.v2 as imageio

    frame = ((x0[idx] + 1) / 2 * 255).clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).numpy()  # (T, H, W, 3)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    imageio.mimsave(path, list(frame), fps=fps, loop=0)
    return path
