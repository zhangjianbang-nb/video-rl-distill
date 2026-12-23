"""命令行入口：pretrain / rl / distill / eval / demo / qat / data-report。

用法（用 ComfyUI venv 的 python，PYTHONPATH=src）：
  python -m video_rl_distill.cli demo   --config configs/demo.json
  python -m video_rl_distill.cli pretrain --config configs/toy.json
  python -m video_rl_distill.cli rl       --config configs/toy.json --ckpt outputs/pretrain.pt
  python -m video_rl_distill.cli distill  --config configs/toy.json --ckpt outputs/rl.pt
  python -m video_rl_distill.cli eval     --config configs/toy.json --ckpt outputs/student_dmd.pt
  python -m video_rl_distill.cli qat      --config configs/toy.json --ckpt outputs/pretrain.pt
  python -m video_rl_distill.cli eval     --config configs/toy.json --ckpt outputs/qat.pt --quant
  python -m video_rl_distill.cli data-report --config configs/real.json   # 筛选+配比报告
"""
from __future__ import annotations

import argparse
import json
import os

import torch

from .eval import evaluate, make_eval_conds, save_gif, save_grid
from .quant import QuantConfig, apply_fake_quant
from .rewards import CompositeReward
from .train import RunConfig, _make_dataset, load_model, run_distill, run_pretrain, run_qat, run_rl


def _build_config(args) -> RunConfig:
    cfg = RunConfig.from_json(args.config) if args.config else RunConfig()
    if getattr(args, "out", None):
        cfg.out_dir = args.out
    if getattr(args, "device", None):
        cfg.device = args.device
    if getattr(args, "seed", None) is not None:
        cfg.seed = args.seed
    return cfg


def cmd_eval(args) -> None:
    cfg = _build_config(args)
    device = torch.device(cfg.device)
    ds = _make_dataset(cfg)
    ds.calibrate(device)
    reward = CompositeReward(ds)
    cond, _ = make_eval_conds(ds, n=args.n_eval)
    model = load_model(args.ckpt, cfg, device)
    if getattr(args, "quant", False):
        ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
        if ckpt.get("quant"):
            apply_fake_quant(model, QuantConfig(**ckpt["quant"]))
            print(f"[eval] --quant 生效: {ckpt['quant']}")
        else:
            print("[eval] 警告: ckpt 无 quant 配置，--quant 忽略（fp32 前向）")
    metrics = evaluate(model, ds, reward, cond, steps=args.steps, device=device, label=args.ckpt)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    out_dir = cfg.out_dir
    os.makedirs(out_dir, exist_ok=True)
    # 重新生成用于可视化（evaluate 内部已生成，这里复用同一随机种子保证一致）
    from .eval import generate

    x0 = generate(model, ds, cond, args.steps, device)
    save_grid(x0, os.path.join(out_dir, f"grid_{os.path.basename(args.ckpt)}.png"))
    save_gif(x0, os.path.join(out_dir, f"sample_{os.path.basename(args.ckpt)}.gif"))
    print(f"[eval] 可视化已保存: {out_dir}/grid_*.png, sample_*.gif")


def cmd_demo(args) -> None:
    """端到端演示：pretrain → eval(教师) → RL 微调 → eval(RL) → DMD 蒸馏 → eval(学生)。"""
    cfg = _build_config(args)
    device = torch.device(cfg.device)
    os.makedirs(cfg.out_dir, exist_ok=True)
    ds = _make_dataset(cfg)
    ds.calibrate(device)
    reward = CompositeReward(ds)
    cond, _ = make_eval_conds(ds, n=16)

    print("=" * 70)
    print("[demo] 1/4 预训练（流匹配）")
    pretrain_ckpt, _ = run_pretrain(cfg)
    m0 = evaluate(load_model(pretrain_ckpt, cfg, device), ds, reward, cond, steps=cfg.teacher_steps, device=device, label="pretrain")
    print(f"[demo] 教师指标: {json.dumps(m0, ensure_ascii=False)}")

    print("[demo] 2/4 Flow-GRPO 强化学习微调")
    rl_ckpt, _ = run_rl(cfg, pretrain_ckpt)
    m1 = evaluate(load_model(rl_ckpt, cfg, device), ds, reward, cond, steps=cfg.teacher_steps, device=device, label="rl")
    print(f"[demo] RL 指标:  {json.dumps(m1, ensure_ascii=False)}")

    print("[demo] 3/4 DMD 蒸馏（教师 → 少步学生）")
    stu_ckpt, _ = run_distill(cfg, rl_ckpt)
    m2 = evaluate(load_model(stu_ckpt, cfg, device), ds, reward, cond, steps=cfg.student_steps, device=device, label="student_dmd")
    print(f"[demo] 学生指标: {json.dumps(m2, ensure_ascii=False)}")

    print("[demo] 4/4 可视化与汇总")
    from .eval import generate

    for name, ckpt, steps in [("pretrain", pretrain_ckpt, cfg.teacher_steps), ("rl", rl_ckpt, cfg.teacher_steps), ("student_dmd", stu_ckpt, cfg.student_steps)]:
        model = load_model(ckpt, cfg, device)
        x0 = generate(model, ds, cond, steps, device)
        save_grid(x0, os.path.join(cfg.out_dir, f"grid_{name}.png"))
        save_gif(x0, os.path.join(cfg.out_dir, f"sample_{name}.gif"))
    summary = {"pretrain": m0, "rl": m1, "student_dmd": m2}
    with open(os.path.join(cfg.out_dir, "demo_metrics.json"), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("=" * 70)
    print(f"[demo] 完成。指标汇总: {cfg.out_dir}/demo_metrics.json；可视化: {cfg.out_dir}/grid_*.png")
    print(f"[demo] 对比: motion_err {m0['motion_err']:.4f} -> {m1['motion_err']:.4f} (RL) -> {m2['motion_err']:.4f} (学生)")
    print(f"[demo]       reward    {m0['reward']:.4f} -> {m1['reward']:.4f} (RL) -> {m2['reward']:.4f} (学生)")


def cmd_data_report(args) -> None:
    """数据层报告：筛选保留/淘汰计数（含原因）+ 配比权重的实现抽样占比 + 全面质检。"""
    cfg = _build_config(args)
    ds = _make_dataset(cfg)
    rep = ds.stats_report()
    os.makedirs(cfg.out_dir, exist_ok=True)
    path = os.path.join(cfg.out_dir, "data_report.json")
    with open(path, "w") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    print(f"[data-report] 已保存: {path}")
    # 全面质检报告：采集核对/清洗明细/质量分布/重复检测/配比
    qc = ds.qc_report()
    qpath = os.path.join(cfg.out_dir, "data_qc_report.json")
    with open(qpath, "w") as f:
        json.dump(qc, f, indent=2, ensure_ascii=False)
    print(f"[data-report] 质检报告已保存: {qpath}")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="video-rl-distill", description="视频扩散模型的 RL（Flow-GRPO）与蒸馏（DMD/PCM）框架")
    sub = p.add_subparsers(dest="cmd", required=True)

    for name in ("pretrain", "rl", "distill", "eval", "demo", "qat", "data-report"):
        sp = sub.add_parser(name)
        sp.add_argument("--config", default=None, help="JSON 配置路径")
        sp.add_argument("--ckpt", default=None, help="基座 checkpoint（rl/distill/qat 的起点；eval 的模型）")
        sp.add_argument("--out", default=None, help="输出目录覆盖")
        sp.add_argument("--device", default=None, help="cpu | mps | cuda")
        sp.add_argument("--seed", type=int, default=None)
        if name == "eval":
            sp.add_argument("--steps", type=int, default=8, help="采样步数")
            sp.add_argument("--n-eval", type=int, default=16)
            sp.add_argument("--quant", action="store_true", help="按 ckpt 内 QuantConfig 启用 fake-quant 前向")
        if name == "demo":
            sp.add_argument("--steps", type=int, default=None)

    args = p.parse_args(argv)
    if args.cmd == "pretrain":
        run_pretrain(_build_config(args))
    elif args.cmd == "rl":
        if not args.ckpt:
            p.error("rl 需要 --ckpt（基座模型）")
        run_rl(_build_config(args), args.ckpt)
    elif args.cmd == "distill":
        if not args.ckpt:
            p.error("distill 需要 --ckpt（教师模型）")
        run_distill(_build_config(args), args.ckpt)
    elif args.cmd == "eval":
        if not args.ckpt:
            p.error("eval 需要 --ckpt")
        cmd_eval(args)
    elif args.cmd == "demo":
        cmd_demo(args)
    elif args.cmd == "qat":
        run_qat(_build_config(args), args.ckpt)
    elif args.cmd == "data-report":
        cmd_data_report(args)


if __name__ == "__main__":
    main()
