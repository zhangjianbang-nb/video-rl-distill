"""微型端到端：pretrain → rl → distill(dmd) → distill(pcm) → eval，全程 CPU。"""
import json
import os
import tempfile

import torch

from video_rl_distill.data import ToyVideoDataset
from video_rl_distill.eval import evaluate, make_eval_conds
from video_rl_distill.rewards import CompositeReward
from video_rl_distill.train import RunConfig, load_model, run_distill, run_pretrain, run_rl


def _tiny_cfg(out_dir):
    cfg = RunConfig()
    cfg.T, cfg.H, cfg.W, cfg.n_blobs = 4, 16, 16, 1
    cfg.model_channels = 8
    cfg.pretrain_steps, cfg.pretrain_batch = 6, 4
    cfg.rl_iters, cfg.rl_groups, cfg.group_size, cfg.rl_steps = 2, 2, 2, 2
    cfg.distill_iters, cfg.student_steps, cfg.teacher_steps = 2, 1, 2
    cfg.out_dir = out_dir
    cfg.device = "cpu"
    cfg.seed = 0
    return cfg


def test_e2e_pipeline():
    with tempfile.TemporaryDirectory() as tmp:
        cfg = _tiny_cfg(tmp)
        ds = ToyVideoDataset()
        ds.calibrate(torch.device("cpu"))
        reward = CompositeReward(ds)
        cond, _ = make_eval_conds(ds, n=4, seed=999)

        pretrain_ckpt, stats0 = run_pretrain(cfg)
        assert os.path.exists(pretrain_ckpt), "pretrain ckpt 未保存"
        assert torch.isfinite(torch.tensor(stats0[-1]["fm_loss"])), "pretrain loss 非有限"

        rl_ckpt, stats1 = run_rl(cfg, pretrain_ckpt)
        assert os.path.exists(rl_ckpt), "rl ckpt 未保存"
        assert torch.isfinite(torch.tensor(stats1[-1]["reward_mean"])), "rl reward 非有限"

        for method in ("dmd", "pcm"):
            cfg.method = method
            loss_key = "dmd_loss" if method == "dmd" else "pcm_loss"
            stu_ckpt, stats2 = run_distill(cfg, rl_ckpt)
            assert os.path.exists(stu_ckpt), f"{method} student ckpt 未保存"
            assert torch.isfinite(torch.tensor(stats2[-1][loss_key])), f"{method} loss 非有限"
            model = load_model(stu_ckpt, cfg, torch.device("cpu"))
            m = evaluate(model, ds, reward, cond, steps=cfg.student_steps,
                         device=torch.device("cpu"), label=method)
            assert all(torch.isfinite(torch.tensor(v)).all() for k, v in m.items() if isinstance(v, (int, float))), f"{method} eval 指标异常: {m}"
            print(f"  [{method}] eval: motion_err={m['motion_err']:.4f} reward={m['reward']:.4f}")

        print("PASS test_e2e_pipeline")


if __name__ == "__main__":
    test_e2e_pipeline()
