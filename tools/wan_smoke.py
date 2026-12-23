"""Wan2.1-T2V-1.3B forward-only smoke：合成权重校验 + 真权重 ODE 采样前向。

两种模式（均 forward-only，无 backward）：
  synthetic  微型随机权重，验证数学路径与键位，零磁盘依赖（单测同款路径）
  real       加载官方 bf16 DiT（meta-init + assign，峰值≈2.8G），
             K 步 rectified-flow Euler 前向；文本嵌入用随机占位
             （umT5-xxl 11.4G 不进内存——本 smoke 只验证 backbone 数学与形状，
             不代表语义生成能力）；RSS 超阈值即中止退出码 2。

用法：
  cd /Users/whu/workspace/ai_workspace/video-rl-distill-20261222
  PYTHONPATH=src /Users/whu/ComfyUI/venv/bin/python tools/wan_smoke.py --mode synthetic
  PYTHONPATH=src /Users/whu/ComfyUI/venv/bin/python tools/wan_smoke.py --mode real \
      --weights /Volumes/whu/models-video-rl-20261223/wan2.1-t2v-1.3b
"""
import argparse
import platform
import resource
import sys
import time

import torch

from video_rl_distill.wan_backbone import WanDiT, load_wan_dit

MAX_RSS_MB = 6000.0  # real 模式峰值红线：超过即中止（bf16 权重 ~2.8G + 激活余量）


def rss_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS ru_maxrss 单位为字节；Linux 为 KB
    return r / 1e6 if platform.system() == "Darwin" else r / 1024.0


def euler_forward(model, x, ctx, steps, t0=1.0, verbose=True):
    """rectified-flow Euler：t 从 t0 降到 0，v = dx/dt，x <- x + (t'-t)*v。"""
    ts = torch.linspace(t0, 0.0, steps + 1)
    for i in range(steps):
        t = ts[i].expand(x.shape[0])
        v = model(x, t, ctx)
        if not torch.isfinite(v).all():
            print(f"ABORT step {i}: v 非有限")
            sys.exit(2)
        x = x + (ts[i + 1] - ts[i]) * v.to(x.dtype)
        if verbose:
            print(f"  step {i}: t={ts[i]:.3f}->{ts[i + 1]:.3f} "
                  f"|v|max={v.abs().max().item():.4f} x_std={x.std().item():.4f} "
                  f"rss={rss_mb():.0f}MB")
        if rss_mb() > MAX_RSS_MB:
            print(f"ABORT: RSS {rss_mb():.0f}MB 超过红线 {MAX_RSS_MB:.0f}MB")
            sys.exit(2)
    return x


def run_synthetic(args):
    torch.manual_seed(args.seed)
    m = WanDiT(dim=48, ffn_dim=96, num_heads=4, num_layers=2,
               freq_dim=32, text_dim=32)
    # modulation 未初始化（官方权重有值）；合成模式置零使 AdaLN 退化为纯残差
    with torch.no_grad():
        for p in m.parameters():
            if p.ndim == 3:
                p.zero_()
    x = torch.randn(1, 16, 2, 8, 8)
    ctx = torch.randn(1, args.ctx_len, 32)
    t0 = time.time()
    out = euler_forward(m, x, ctx, steps=2)
    assert out.shape == x.shape, out.shape
    assert torch.isfinite(out).all()
    print(f"SYNTHETIC PASS: out{tuple(out.shape)} finite, "
          f"2 steps in {time.time() - t0:.1f}s, rss={rss_mb():.0f}MB")


def run_real(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    print(f"[wan] pre-load rss={rss_mb():.0f}MB, threads={args.threads}")
    t0 = time.time()
    m = load_wan_dit(args.weights, dtype=dtype)
    print(f"[wan] load done in {time.time() - t0:.1f}s, rss={rss_mb():.0f}MB")
    if rss_mb() > MAX_RSS_MB:
        print(f"ABORT: 加载后 RSS {rss_mb():.0f}MB 超红线")
        sys.exit(2)
    x = torch.randn(1, 16, args.frames, args.height, args.width).to(dtype)
    # 随机占位文本嵌入：仅验证 backbone 数学/形状（umT5 不进内存，见模块 docstring）
    ctx = (torch.randn(1, args.ctx_len, 4096) * 0.5).to(dtype)
    t0 = time.time()
    out = euler_forward(m, x, ctx, steps=args.steps)
    assert torch.isfinite(out).all()
    print(f"REAL PASS: {args.steps} 步 Euler 前向 {time.time() - t0:.1f}s, "
          f"out{tuple(out.shape)} finite, peak rss={rss_mb():.0f}MB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["synthetic", "real"], default="synthetic")
    ap.add_argument("--weights", default="/Volumes/whu/models-video-rl-20261223/wan2.1-t2v-1.3b")
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--frames", type=int, default=2)
    ap.add_argument("--height", type=int, default=8)
    ap.add_argument("--width", type=int, default=8)
    ap.add_argument("--ctx-len", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    args = ap.parse_args()
    if args.mode == "synthetic":
        run_synthetic(args)
    else:
        run_real(args)


if __name__ == "__main__":
    main()