"""训练循环：pretrain（流匹配预训练）/ rl（Flow-GRPO 微调）/ distill（DMD 或 PCM 蒸馏）。

所有函数接收 RunConfig（JSON 可配），返回 (checkpoint_path, 统计列表)。
"""
from __future__ import annotations

import copy
import json
import os
import time
from dataclasses import asdict, dataclass, field

import torch

from . import flow
from .data import ToyDataConfig, ToyVideoDataset
from .methods import DMDConfig, DMDTrainer, GRPOConfig, FlowGRPOTrainer, PCMConfig, PCMTrainer
from .model import TinyVideoDenoiser, count_parameters
from .rewards import CompositeReward
from .samplers import sample_ode


@dataclass
class RunConfig:
    # 数据
    T: int = 8
    H: int = 32
    W: int = 32
    n_blobs: int = 2
    # 模型
    model_channels: int = 32
    cond_dim: int = 7
    # 预训练
    pretrain_steps: int = 300
    pretrain_batch: int = 8
    pretrain_lr: float = 3e-4
    # RL（Flow-GRPO）
    rl_iters: int = 10
    rl_groups: int = 4
    group_size: int = 4
    rl_steps: int = 4
    noise_scale: float = 1.0
    clip_eps: float = 1e-4
    kl_coef: float = 0.04
    rl_lr: float = 1e-4
    rl_epochs: int = 1
    # 蒸馏
    method: str = "dmd"          # dmd | pcm
    student_steps: int = 2
    teacher_steps: int = 8
    distill_iters: int = 20
    reg_weight: float = 0.1
    n_phases: int = 2
    pcm_data_source: str = "teacher"
    # 公共
    seed: int = 0
    device: str = "cpu"
    out_dir: str = "outputs"

    @classmethod
    def from_json(cls, path: str) -> "RunConfig":
        with open(path) as f:
            data = json.load(f)
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


def _make_dataset(cfg: RunConfig) -> ToyVideoDataset:
    return ToyVideoDataset(ToyDataConfig(T=cfg.T, H=cfg.H, W=cfg.W, n_blobs=cfg.n_blobs))


def _save_ckpt(path: str, model: torch.nn.Module, cfg: RunConfig, extra: dict | None = None) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({"model": model.state_dict(), "config": asdict(cfg), "extra": extra or {}}, path)
    return path


def load_model(path: str, cfg: RunConfig, device: torch.device) -> TinyVideoDenoiser:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = TinyVideoDenoiser(cond_dim=cfg.cond_dim, model_channels=cfg.model_channels).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


# ---------------- 预训练 ----------------
def run_pretrain(cfg: RunConfig) -> tuple[str, list[dict]]:
    device = torch.device(cfg.device)
    torch.manual_seed(cfg.seed)
    ds = _make_dataset(cfg)
    model = TinyVideoDenoiser(cond_dim=cfg.cond_dim, model_channels=cfg.model_channels).to(device)
    print(f"[pretrain] params={count_parameters(model):,} device={device}")
    opt = torch.optim.Adam(model.parameters(), lr=cfg.pretrain_lr)
    gen = torch.Generator().manual_seed(cfg.seed)
    stats = []
    t0 = time.time()
    for step in range(1, cfg.pretrain_steps + 1):
        x0, cond = ds.sample_batch(cfg.pretrain_batch, device, gen)
        loss, _ = flow.fm_loss(model, x0, cond, generator=gen)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        stats.append({"step": step, "fm_loss": loss.item()})
        if step % 50 == 0 or step == cfg.pretrain_steps:
            print(f"[pretrain] step {step}/{cfg.pretrain_steps} fm_loss={loss.item():.4f} ({time.time()-t0:.0f}s)")
    path = _save_ckpt(os.path.join(cfg.out_dir, "pretrain.pt"), model, cfg, {"steps": cfg.pretrain_steps})
    return path, stats


# ---------------- RL 微调（Flow-GRPO） ----------------
def run_rl(cfg: RunConfig, base_ckpt: str | None = None) -> tuple[str, list[dict]]:
    device = torch.device(cfg.device)
    torch.manual_seed(cfg.seed + 1)
    ds = _make_dataset(cfg)
    ds.calibrate(device)
    init_path = base_ckpt or os.path.join(cfg.out_dir, "pretrain.pt")
    policy = load_model(init_path, cfg, device)
    policy.train()
    reference = copy.deepcopy(policy)
    for p in reference.parameters():
        p.requires_grad_(False)
    reference.eval()
    reward = CompositeReward(ds)
    trainer = FlowGRPOTrainer(
        policy, reference, reward,
        GRPOConfig(group_size=cfg.group_size, rl_steps=cfg.rl_steps, noise_scale=cfg.noise_scale,
                   clip_eps=cfg.clip_eps, kl_coef=cfg.kl_coef, epochs=cfg.rl_epochs),
        torch.optim.Adam(policy.parameters(), lr=cfg.rl_lr),
    )
    gen = torch.Generator().manual_seed(cfg.seed + 2)
    noise_shape = (cfg.T, 3, cfg.H, cfg.W)
    stats = []
    t0 = time.time()
    for it in range(1, cfg.rl_iters + 1):
        base_conds, _ = ds.sample_conditions(cfg.rl_groups, device, gen)
        s = trainer.train_iteration(base_conds, noise_shape, gen)
        stats.append(s)
        print(f"[rl] iter {it}/{cfg.rl_iters} reward={s['reward_mean']:.4f} pl={s['policy_loss']:.4f} kl={s['kl']:.4f} ({time.time()-t0:.0f}s)")
    path = _save_ckpt(os.path.join(cfg.out_dir, "rl.pt"), policy, cfg, {"base_ckpt": init_path, "iters": cfg.rl_iters})
    return path, stats


# ---------------- 蒸馏（DMD / PCM） ----------------
def run_distill(cfg: RunConfig, base_ckpt: str | None = None) -> tuple[str, list[dict]]:
    device = torch.device(cfg.device)
    torch.manual_seed(cfg.seed + 3)
    ds = _make_dataset(cfg)
    ds.calibrate(device)
    init_path = base_ckpt or os.path.join(cfg.out_dir, "rl.pt")
    teacher = load_model(init_path, cfg, device)
    for p in teacher.parameters():
        p.requires_grad_(False)
    teacher.eval()
    gen = torch.Generator().manual_seed(cfg.seed + 4)
    stats = []
    t0 = time.time()

    if cfg.method == "dmd":
        student = copy.deepcopy(teacher)
        for p in student.parameters():
            p.requires_grad_(True)
        student.train()
        fake = copy.deepcopy(teacher)
        for p in fake.parameters():
            p.requires_grad_(True)
        fake.train()
        trainer = DMDTrainer(student, teacher, fake, DMDConfig(
            student_steps=cfg.student_steps, teacher_steps=cfg.teacher_steps, reg_weight=cfg.reg_weight))
        noise_shape = (cfg.T, 3, cfg.H, cfg.W)
        for it in range(1, cfg.distill_iters + 1):
            cond, _ = ds.sample_conditions(cfg.pretrain_batch, device, gen)
            z = torch.randn(cfg.pretrain_batch, *noise_shape, device=device, generator=gen)
            s = trainer.train_iteration(z, cond, gen)
            stats.append(s)
            if it % 5 == 0 or it == cfg.distill_iters:
                print(f"[dmd] iter {it}/{cfg.distill_iters} dmd={s['dmd_loss']:.4f} fake={s['fake_loss']:.4f} reg={s['reg_loss']:.4f} ({time.time()-t0:.0f}s)")
        out_model = student
    elif cfg.method == "pcm":
        student = copy.deepcopy(teacher)
        for p in student.parameters():
            p.requires_grad_(True)
        student.train()
        trainer = PCMTrainer(student, teacher, PCMConfig(
            n_phases=cfg.n_phases, data_source=cfg.pcm_data_source, teacher_steps=cfg.teacher_steps))
        noise_shape = (cfg.T, 3, cfg.H, cfg.W)
        for it in range(1, cfg.distill_iters + 1):
            if cfg.pcm_data_source == "teacher":
                cond, _ = ds.sample_conditions(cfg.pretrain_batch, device, gen)
                z = torch.randn(cfg.pretrain_batch, *noise_shape, device=device, generator=gen)
                with torch.no_grad():
                    x0_data = sample_ode(teacher, z, cond, cfg.teacher_steps)
            else:
                x0_data, cond = ds.sample_batch(cfg.pretrain_batch, device, gen)
            s = trainer.train_iteration(x0_data, cond, gen)
            stats.append(s)
            if it % 5 == 0 or it == cfg.distill_iters:
                print(f"[pcm] iter {it}/{cfg.distill_iters} loss={s['pcm_loss']:.4f} ({time.time()-t0:.0f}s)")
        out_model = student
    else:
        raise ValueError(f"unknown distill method: {cfg.method}")

    path = _save_ckpt(os.path.join(cfg.out_dir, f"student_{cfg.method}.pt"), out_model, cfg,
                      {"teacher_ckpt": init_path, "method": cfg.method, "iters": cfg.distill_iters})
    return path, stats
