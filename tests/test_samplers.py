"""采样器与三大训练器（GRPO/DMD/PCM）的微型端到端测试。"""
import copy
import math

import torch

from video_rl_distill import flow
from video_rl_distill.data import ToyVideoDataset, ToyDataConfig
from video_rl_distill.model import TinyVideoDenoiser
from video_rl_distill.samplers import gaussian_logp, sample_ode, sample_ode_grad, sample_sde
from video_rl_distill.methods.flow_grpo import GRPOConfig, FlowGRPOTrainer
from video_rl_distill.methods.dmd import DMDConfig, DMDTrainer
from video_rl_distill.methods.pcm import PCMConfig, PCMTrainer
from video_rl_distill.rewards import CompositeReward


def _setup(device, B=2):
    cfg = ToyDataConfig(T=4, H=16, W=16, n_blobs=1)
    ds = ToyVideoDataset(cfg)
    ds.calibrate(device)
    model = TinyVideoDenoiser(cond_dim=7, model_channels=8)
    cond, meta = ds.sample_conditions(B, device)
    return ds, model, cond, meta


def test_ode_sampler_shape():
    device = torch.device("cpu")
    ds, model, cond, _ = _setup(device)
    x1 = torch.randn(2, 4, 3, 16, 16)  # (B, T, C, H, W)
    x0 = sample_ode(model, x1, cond, steps=4, generator=torch.Generator().manual_seed(0))
    assert x0.shape == x1.shape and torch.isfinite(x0).all()
    x0g = sample_ode_grad(model, x1, cond, steps=3)
    assert x0g.requires_grad, "sample_ode_grad 应可导"
    print("PASS test_ode_sampler_shape")


def test_sde_logprob_consistency():
    device = torch.device("cpu")
    ds, model, cond, _ = _setup(device)
    torch.manual_seed(0)
    x1 = torch.randn(2, 4, 3, 16, 16)
    x0, recs = sample_sde(model, x1, cond, steps=3, noise_scale=1.0,
                          generator=torch.Generator().manual_seed(0), return_logprobs=True)
    assert len(recs) == 3 and x0.shape == x1.shape
    for x, t, dt, sigma, x_next, logp in recs:
        assert x.shape == x_next.shape and torch.isfinite(logp).all()
        # 用记录重算 logp 应一致
        v = model(x, torch.full((x.shape[0],), t, device=device), cond)
        mean = x + dt * v
        lp = gaussian_logp(x_next, mean, sigma)
        assert torch.allclose(lp, logp, atol=1e-4), "logp 重算不一致"
    print("PASS test_sde_logprob_consistency")


def test_grpo_trainer():
    device = torch.device("cpu")
    ds, model, cond, meta = _setup(device, B=4)
    reward = CompositeReward(ds, calib_seed=5)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    ref = copy.deepcopy(model)
    trainer = FlowGRPOTrainer(model, ref, reward, GRPOConfig(group_size=2, rl_steps=2, epochs=1), opt)
    base = cond[:2]  # 2 组，每组 2 样本
    info = trainer.train_iteration(base, noise_shape=(4, 3, 16, 16),
                                   generator=torch.Generator().manual_seed(0))
    assert torch.isfinite(torch.tensor(info["reward_mean"])), "reward_mean 非有限"
    assert torch.isfinite(torch.tensor(info["policy_loss"])) and torch.isfinite(torch.tensor(info["kl"]))
    print(f"PASS test_grpo_trainer (reward_mean={info['reward_mean']:.4f}, kl={info['kl']:.4f})")


def test_dmd_trainer():
    device = torch.device("cpu")
    ds, teacher, cond, meta = _setup(device)
    student = copy.deepcopy(teacher)
    fake = copy.deepcopy(teacher)
    cfg = DMDConfig(student_steps=1, teacher_steps=2, reg_weight=0.0)
    trainer = DMDTrainer(student, teacher, fake, cfg)
    z = torch.randn(2, 4, 3, 16, 16, generator=torch.Generator().manual_seed(0))
    info = trainer.train_iteration(z, cond, torch.Generator().manual_seed(0))
    assert math.isfinite(info["dmd_loss"]), "dmd_loss 非有限"
    assert info["g_norm"] > 0, "DMD 梯度应为非零"
    print(f"PASS test_dmd_trainer (dmd_loss={info['dmd_loss']:.4f}, g_norm={info['g_norm']:.4f})")


def test_pcm_trainer():
    device = torch.device("cpu")
    ds, teacher, cond, meta = _setup(device)
    student = copy.deepcopy(teacher)
    cfg = PCMConfig(n_phases=2, ema_decay=0.99)
    trainer = PCMTrainer(student, teacher, cfg)
    x0, cond_s = ds.sample_batch(2, device)
    info = trainer.train_iteration(x0, cond_s, torch.Generator().manual_seed(0))
    assert math.isfinite(info["pcm_loss"]), "pcm_loss 非有限"
    z = torch.randn(2, 4, 3, 16, 16, generator=torch.Generator().manual_seed(0))
    out = trainer.sample(z, cond_s)
    assert out.shape == z.shape and torch.isfinite(out).all()
    print(f"PASS test_pcm_trainer (pcm_loss={info['pcm_loss']:.4f})")


if __name__ == "__main__":
    test_ode_sampler_shape()
    test_sde_logprob_consistency()
    test_grpo_trainer()
    test_dmd_trainer()
    test_pcm_trainer()
