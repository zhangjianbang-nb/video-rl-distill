"""DMD（Distribution Matching Distillation，arXiv:2311.18828 / DMD2 2405.14867）：
把多步教师蒸馏成少步学生生成器。

本框架的流匹配实现（推导见 docs/REPORT.md 附录）：
  - 学生 x0_s = G_θ(z) 由 K 步可微 ODE 采样得到；
  - fake-score 网 f_φ 在线学习学生输出分布的 score（对学生样本做流匹配回归）；
  - DMD 梯度信号（对 KL(q_θ || p_teacher) 的一阶近似/梯度隔离）：
        g = w(t) * (v_real(x_t) - v_fake(x_t)),   w(t) = (1-t)/t（standard，基线）
        或 (1-t)^2/t（squared，消融；见 flow.dmd_weight 与 ChatGPT 评审 REPORT §4.2/§4.5）
    以「目标回归」方式注入学生：loss = 0.5 * ||x0_s - (x0_s - g).detach()||^2，
    其对 x0_s 的梯度恰为 g，再经采样链反传到 θ；
  - 可选回归锚（DMD1 风格）：学生输出向教师 ODE 采样配对回归，稳定训练。

DMD2 的 GAN 项与 two time-scale update rule 未实现（见 README「已知简化」）。
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .. import flow
from ..samplers import sample_ode, sample_ode_grad


@dataclass
class DMDConfig:
    student_steps: int = 2       # 学生少步数 K
    teacher_steps: int = 8       # 教师 ODE 步数（回归锚用）
    t_min: float = 0.02          # DMD score 评估的 t 范围
    t_max: float = 0.98
    reg_weight: float = 0.1      # 回归锚权重（0 = 纯 DMD2 风格）
    weight_mode: str = "standard"  # DMD 权重：standard=(1-t)/t（基线）/ squared=(1-t)^2/t（消融）
    fake_lr: float = 1e-4        # fake-score 网学习率（two time-scale：通常大于学生）
    student_lr: float = 1e-4
    grad_clip: float = 1.0


class DMDTrainer:
    def __init__(self, student: torch.nn.Module, teacher: torch.nn.Module, fake_score: torch.nn.Module, cfg: DMDConfig):
        self.student = student
        self.teacher = teacher
        self.fake = fake_score
        self.cfg = cfg
        self.student_opt = torch.optim.Adam(student.parameters(), lr=cfg.student_lr)
        self.fake_opt = torch.optim.Adam(fake_score.parameters(), lr=cfg.fake_lr)

    @torch.no_grad()
    def sample_student(self, z: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """学生少步采样（推理/评估用，不带梯度）。"""
        return sample_ode(self.student, z, cond, self.cfg.student_steps)

    def train_iteration(self, z: torch.Tensor, cond: torch.Tensor, generator: torch.Generator | None = None):
        """一轮 DMD 更新。z: 初始噪声 (B,T,C,H,W)；cond: (B,K)。返回统计字典。"""
        device, dtype = z.device, z.dtype
        # 1) 学生少步生成（可微，梯度穿过采样链）
        x0_s = sample_ode_grad(self.student, z, cond, self.cfg.student_steps)

        # 2) fake-score 网更新：对学生输出做流匹配回归（two time-scale 的快网）
        x0_s_det = x0_s.detach()
        t_f = flow.sample_t(z.shape[0], device, dtype, "uniform", self.cfg.t_min, self.cfg.t_max, generator)
        x1_f = torch.randn_like(x0_s_det, generator=generator)
        x_t_f = flow.interpolate(x0_s_det, x1_f, t_f)
        v_pred = self.fake(x_t_f, t_f, cond)
        loss_fake = torch.nn.functional.mse_loss(v_pred, x1_f - x0_s_det)
        self.fake_opt.zero_grad(set_to_none=True)
        loss_fake.backward()
        self.fake_opt.step()

        # 3) DMD 梯度信号（一阶近似：score 网在 x_t 处取值，不回传二阶项）
        with torch.no_grad():
            t_d = flow.sample_t(z.shape[0], device, dtype, "uniform", self.cfg.t_min, self.cfg.t_max, generator)
            eps = torch.randn_like(x0_s_det, generator=generator)
            x_t_d = flow.interpolate(x0_s_det, eps, t_d)
            v_real = self.teacher(x_t_d, t_d, cond)
            v_fake = self.fake(x_t_d, t_d, cond)
            w = flow.dmd_weight(t_d, self.cfg.weight_mode).view(t_d.shape[0], *([1] * (v_real.dim() - 1)))
            g = w * (v_real - v_fake)
        target = (x0_s_det - g).detach()
        loss_dmd = 0.5 * ((x0_s - target) ** 2).mean()

        # 4) 可选回归锚（DMD1 风格）：向教师 ODE 输出回归
        loss_reg = x0_s.new_tensor(0.0)
        if self.cfg.reg_weight > 0:
            with torch.no_grad():
                x0_t = sample_ode(self.teacher, z, cond, self.cfg.teacher_steps)
            loss_reg = torch.nn.functional.mse_loss(x0_s, x0_t)

        loss = loss_dmd + self.cfg.reg_weight * loss_reg
        self.student_opt.zero_grad(set_to_none=True)
        loss.backward()
        if self.cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(self.student.parameters(), self.cfg.grad_clip)
        self.student_opt.step()

        return {
            "dmd_loss": loss_dmd.item(),
            "fake_loss": loss_fake.item(),
            "reg_loss": loss_reg.item() if torch.is_tensor(loss_reg) else 0.0,
            "g_norm": g.norm().item(),
        }
