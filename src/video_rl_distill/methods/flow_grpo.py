"""Flow-GRPO（arXiv:2505.05470）：flow matching 模型的在线策略梯度 RL 微调。

要点（对应论文）：
  1. ODE→SDE：采样时注入高斯噪声，把去噪链变成 MDP，策略为高斯分布
     π(x_{t+dt} | x_t) = N(mean_euler(x_t), sigma_t^2 I)；
  2. GRPO：同一条件采 G 个样本组成组，组内归一化奖励得相对优势（无需 value 网络）；
  3. PPO-clip + 对参考模型的 KL 正则（高斯同方差 KL 有解析式）；
  4. denoising step reduction：RL rollout 可用少于推理的步数（cfg.rl_steps）。

每步存储 (x_t, dt, sigma, x_next, logp_old, adv) 供更新阶段重算比率与 KL。
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from ..samplers import gaussian_logp, sample_sde


@dataclass
class GRPOConfig:
    group_size: int = 4          # G：每组样本数
    rl_steps: int = 4            # SDE rollout 步数（可小于推理步数）
    noise_scale: float = 1.0     # SDE 噪声尺度
    clip_eps: float = 1e-4       # PPO clip（扩散 RL 常用小值，Flow-GRPO/DanceGRPO 实践）
    kl_coef: float = 0.04        # KL 正则系数
    epochs: int = 1              # 每轮 rollout 的策略更新 epochs
    grad_clip: float = 1.0


class FlowGRPOTrainer:
    def __init__(self, policy: torch.nn.Module, reference: torch.nn.Module, reward, cfg: GRPOConfig, optimizer: torch.optim.Optimizer):
        self.policy = policy
        self.reference = reference
        self.reward = reward
        self.cfg = cfg
        self.opt = optimizer

    def train_iteration(self, base_conds: torch.Tensor, noise_shape: tuple, generator: torch.Generator | None = None):
        """一轮完整 Flow-GRPO：rollout → epochs 次 PPO 更新。

        base_conds: (n_groups, K)；noise_shape: (T, C, H, W)。返回统计字典。
        """
        G = self.cfg.group_size
        conds = base_conds.repeat_interleave(G, dim=0)
        n_groups = base_conds.shape[0]
        x1 = torch.randn(conds.shape[0], *noise_shape, device=conds.device, generator=generator)
        x0, records = sample_sde(self.policy, x1, conds, self.cfg.rl_steps, self.cfg.noise_scale, generator, return_logprobs=True)
        rewards, comps = self.reward(x0, conds)
        R = rewards.view(n_groups, G)
        # 退化组守卫：组内奖励方差≈0 时归一化会把数值噪声放大成巨优势（方向纯噪声），置 0
        r_std = R.std(dim=1, keepdim=True)
        adv = torch.where(
            r_std > 1e-6,
            (R - R.mean(dim=1, keepdim=True)) / (r_std + 1e-6),
            torch.zeros_like(R),
        ).view(-1)
        transitions = [(x_t, t, dt, sigma, x_next, logp, adv) for (x_t, t, dt, sigma, x_next, logp) in records]
        batch = {"conds": conds, "transitions": transitions}

        stats = {"reward_mean": rewards.mean().item(), "policy_loss": 0.0, "kl": 0.0, "clip_frac": 0.0, "n_updates": 0}
        for _ in range(self.cfg.epochs):
            s = self._update(batch)
            stats["policy_loss"] += s["policy_loss"]
            stats["kl"] += s["kl"]
            stats["clip_frac"] += s["clip_frac"]
            stats["n_updates"] += s["n"]
        stats["policy_loss"] /= max(self.cfg.epochs, 1)
        stats["kl"] /= max(self.cfg.epochs, 1)
        stats["clip_frac"] /= max(self.cfg.epochs, 1)
        return stats

    def _update(self, batch: dict) -> dict:
        conds = batch["conds"]
        self.opt.zero_grad(set_to_none=True)
        agg = {"policy_loss": 0.0, "kl": 0.0, "clip_frac": 0.0, "n": 0}
        for (x_t, t, dt, sigma, x_next, logp_old, adv) in batch["transitions"]:
            tt = torch.full((x_t.shape[0],), t, device=x_t.device, dtype=x_t.dtype)
            v = self.policy(x_t, tt, conds)
            mean_new = x_t + dt * v
            logp_new = gaussian_logp(x_next, mean_new, sigma)
            ratio = torch.exp(logp_new - logp_old)
            policy_loss = -torch.min(
                ratio * adv,
                torch.clamp(ratio, 1 - self.cfg.clip_eps, 1 + self.cfg.clip_eps) * adv,
            ).mean()
            with torch.no_grad():
                v_ref = self.reference(x_t, tt, conds)
                mean_ref = x_t + dt * v_ref
            # 同方差高斯 KL 解析式：||mu_theta - mu_ref||^2 / (2 sigma^2)
            # 必须在 no_grad 外计算：KL 惩罚的梯度要流回策略（no_grad 里它只是常数，正则失效）
            kl = ((mean_new - mean_ref) ** 2).sum(dim=(1, 2, 3, 4)) / (2 * sigma ** 2)
            loss = policy_loss + self.cfg.kl_coef * kl.mean()
            loss.backward()
            agg["policy_loss"] += policy_loss.item()
            agg["kl"] += kl.mean().item()
            agg["clip_frac"] += ((ratio - 1).abs() > self.cfg.clip_eps).float().mean().item()
            agg["n"] += 1
        if self.cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.cfg.grad_clip)
        self.opt.step()
        return {k: (v / max(agg["n"], 1) if k != "n" else agg["n"]) for k, v in agg.items()}
