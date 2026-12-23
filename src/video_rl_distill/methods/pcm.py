"""PCM（Phased Consistency Model，arXiv:2405.18407）的流匹配适配简化版：相位一致性蒸馏。

要点：
  - 学生 f_θ(x_t, t) 直接预测 x0（x̂0 = x_t - t * v_θ(x_t, t)）；
  - 把 [0, 1] 切成 P 个相位；同一相位内相邻噪声水平 (t, t') 做一致性约束
    （EMA target 网络防坍缩），末相位（含 t→0）边界回归真值 x0；
  - 推理：每相位一次「预测 x0 → 重加噪到下一相位水平」迭代，P 次模型调用出片。

与官方 PCM 的差异（见 README「已知简化」）：官方在 latent 空间对教师 PF-ODE 轨迹
做相位一致性 + 边界条件，本实现用前向插值近似轨迹点、用真值/教师样本作数据。
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import torch

from .. import flow
from ..samplers import sample_ode


@dataclass
class PCMConfig:
    n_phases: int = 2            # 相位数 P（推理即 P 次模型调用）
    ema_decay: float = 0.995
    data_source: str = "teacher"  # "teacher"（教师 ODE 采样）或 "real"（真值数据）
    teacher_steps: int = 8
    loss: str = "huber"          # huber | l2


class PCMTrainer:
    def __init__(self, student: torch.nn.Module, teacher: torch.nn.Module, cfg: PCMConfig):
        self.student = student
        self.teacher = teacher
        self.cfg = cfg
        self.ema = copy.deepcopy(student)
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.opt = torch.optim.Adam(student.parameters(), lr=1e-4)
        # 相位边界：b_0 = 1 > b_1 > ... > b_P = 0
        self.boundaries = torch.linspace(1.0, 0.0, cfg.n_phases + 1)

    def _x0_pred(self, model: torch.nn.Module, x_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        return flow.x0_from_velocity(x_t, model(x_t, t, cond), t)

    def _update_ema(self) -> None:
        d = self.cfg.ema_decay
        with torch.no_grad():
            for p_ema, p in zip(self.ema.parameters(), self.student.parameters()):
                p_ema.mul_(d).add_(p.detach(), alpha=1 - d)
            for b_ema, b in zip(self.ema.buffers(), self.student.buffers()):
                b_ema.copy_(b)

    def train_iteration(self, x0_data: torch.Tensor, cond: torch.Tensor, generator: torch.Generator | None = None):
        """一轮 PCM 更新。x0_data: (B,T,C,H,W) 蒸馏数据（教师采样或真值）。"""
        device, dtype = x0_data.device, x0_data.dtype
        B = x0_data.shape[0]
        P = self.cfg.n_phases
        # 每个样本随机选一个相位，在相位内采 (t, t')，t' = t - delta（仍在相位内）
        phase = torch.randint(0, P, (B,), device=device, generator=generator)
        lo = self.boundaries[phase + 1]  # 相位小端
        hi = self.boundaries[phase]      # 相位大端
        u = torch.rand(B, device=device, dtype=dtype, generator=generator)
        t = lo + (hi - lo) * u
        delta = (hi - lo) * 0.5 * torch.rand(B, device=device, dtype=dtype, generator=generator)
        t2 = (t - delta).clamp_min(lo)
        eps = torch.randn_like(x0_data, generator=generator)
        x_t = flow.interpolate(x0_data, eps, t)
        x_t2 = flow.interpolate(x0_data, eps, t2)

        pred = self._x0_pred(self.student, x_t, t, cond)
        with torch.no_grad():
            target = self._x0_pred(self.ema, x_t2, t2, cond)
        # 末相位（t→0 边界）：直接回归数据 x0
        last_phase = (phase == P - 1)
        boundary_target = x0_data
        target = torch.where(last_phase.view(-1, 1, 1, 1, 1), boundary_target, target)

        if self.cfg.loss == "huber":
            loss = torch.nn.functional.smooth_l1_loss(pred, target.detach())
        else:
            loss = torch.nn.functional.mse_loss(pred, target.detach())

        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.student.parameters(), 1.0)
        self.opt.step()
        self._update_ema()
        return {"pcm_loss": loss.item()}

    @torch.no_grad()
    def sample(self, z: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """相位少步采样：每相位预测 x0 → 重加噪到下一相位水平。P 次模型调用。"""
        x = z
        P = self.cfg.n_phases
        for i in range(P):
            t_cur = torch.full((z.shape[0],), float(self.boundaries[i]), device=z.device, dtype=z.dtype)
            x0_pred = self._x0_pred(self.student, x, t_cur, cond)
            if i < P - 1:
                t_next = torch.full((z.shape[0],), float(self.boundaries[i + 1]), device=z.device, dtype=z.dtype)
                eps = torch.randn_like(x0_pred)
                x = flow.interpolate(x0_pred, eps, t_next)
            else:
                x = x0_pred
        return x
