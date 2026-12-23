"""真实数据层测试：筛选/配比纯函数 + 合成缓存数据集 + 真实数据存在时实跑（缺失则跳过）。"""
import json
import os
import tempfile

import torch

from video_rl_distill import flow
from video_rl_distill.model import TinyVideoDenoiser
from video_rl_distill.realdata import (
    MixConfig,
    RealDataConfig,
    RealVideoDataset,
    apply_filter,
    decode_clip,
)

ROOT = "/Volumes/whu/datasets"
MIX = os.path.join(os.path.dirname(__file__), "..", "configs", "data_mix.json")


def _fake_source(base: str, name: str, n: int, T: int = 2, H: int = 4, W: int = 4):
    """合成一个源目录：manifest + 空 raw 文件 + 预解码缓存 + 统计缓存（跳过真解码）。"""
    raw = os.path.join(base, name, "raw", "clips")
    os.makedirs(raw, exist_ok=True)
    paths, stack, stats = [], [], []
    for i in range(n):
        p = os.path.join(raw, f"c{i}.mp4")
        open(p, "wb").write(b"")
        paths.append(p)
        stack.append(torch.randn(T, 3, H, W) * 0.5 + 0.25 * i)  # 量级足以区分指纹（*0.01 会全部量化成同一指纹）
        stats.append({"path": p, "motion": 0.01 + 0.001 * i, "sharp": 1e-3 + 1e-3 * i,
                      "n_frames": 10, "color_mean": [0.1 * i, 0.0, 0.0]})
    torch.save({"paths": paths, "stack": torch.stack(stack)}, os.path.join(base, name, "clips.pt"))
    with open(os.path.join(base, name, "stats.json"), "w") as f:
        json.dump({"paths": paths, "stats": stats}, f)
    with open(os.path.join(base, name, "manifest.json"), "w") as f:
        json.dump({"repo": "fake"}, f)


def test_filter_and_mix_pure():
    """筛选掩码逻辑 + 多源配比抽样实现占比 ≈ 配置权重。"""
    from video_rl_distill.realdata import FilterConfig

    stats = [
        {"motion": 0.10, "sharp": 1e-2, "n_frames": 20},   # keep
        {"motion": 0.001, "sharp": 1e-2, "n_frames": 20},  # drop: motion
        {"motion": 0.10, "sharp": 1e-6, "n_frames": 20},   # drop: sharp
        {"motion": 0.10, "sharp": 1e-2, "n_frames": 4},    # drop: frames
    ]
    keep = apply_filter(stats, FilterConfig(min_motion=0.002, min_sharp=1e-5, min_frames=8))
    assert keep == [True, False, False, False]

    with tempfile.TemporaryDirectory() as tmp:
        _fake_source(tmp, "src_a", 6)
        _fake_source(tmp, "src_b", 6)
        mix = MixConfig(weights={"src_a": 0.7, "src_b": 0.3},
                        filter=FilterConfig(min_motion=0.0, min_sharp=0.0, min_frames=0))
        ds = RealVideoDataset(tmp, mix, RealDataConfig(T=2, H=4, W=4), verbose=False)
        assert len(ds.clips) == 12
        gen = torch.Generator().manual_seed(0)
        counts = {"src_a": 0, "src_b": 0}
        for _ in range(4000):
            counts[ds.clips[ds._sample_indices(1, gen)[0]]["source"]] += 1
        shares = {k: v / 4000 for k, v in counts.items()}
        assert abs(shares["src_a"] - 0.7) < 0.05 and abs(shares["src_b"] - 0.3) < 0.05
        x0, cond = ds.sample_batch(5, torch.device("cpu"), gen)
        assert x0.shape == (5, 2, 3, 4, 4) and cond.shape == (5, 7)
        assert torch.allclose(cond[:, :4].sum(dim=1), torch.ones(5))  # palette one-hot
        assert cond[:, 4].min().item() >= 0.05 - 1e-6 and cond[:, 4].max().item() <= 0.35 + 1e-6


def test_real_dataset_if_available():
    """真实数据在盘时：解码形状/值域 + 筛选后规模 + 配比报告字段。"""
    if not os.path.exists(os.path.join(ROOT, "manifest.json")):
        print("SKIP test_real_dataset_if_available: 移动硬盘数据集不在盘")
        return
    mix = MixConfig.from_json(MIX)
    ds = RealVideoDataset(ROOT, mix, RealDataConfig(T=8, H=32, W=32), verbose=False)
    assert ds.report["n_clips"] > 0
    rep = ds.stats_report(n_draws=400)
    assert set(rep["per_source"]) >= {"kinetics_mini", "ucf101_subset"}
    assert abs(sum(rep["realized_shares"].values()) - 1.0) < 1e-9
    gen = torch.Generator().manual_seed(0)
    x0, cond = ds.sample_batch(4, torch.device("cpu"), gen)
    assert x0.shape == (4, 8, 3, 32, 32)
    assert x0.min().item() >= -1.0 and x0.max().item() <= 1.0
    p = ds.clips[0]["path"]
    x, n = decode_clip(p, 8, 32, 32)
    assert x.shape == (8, 3, 32, 32) and n > 0


def test_dedup_same_content():
    """去重环节：同内容不同路径的两份 clip 只留首个；dedup=False 时全保留。"""
    from video_rl_distill.realdata import content_fingerprint

    with tempfile.TemporaryDirectory() as tmp:
        _fake_source(tmp, "src_a", 4)
        # 手工注入一份与 c0 同内容的副本（不同路径、同一张量）；
        # 路径须按磁盘枚举的排序序插入（c0.mp4 < c0dup.mp4 < c1.mp4），否则缓存校验失配
        raw = os.path.join(tmp, "src_a", "raw", "clips")
        blob = torch.load(os.path.join(tmp, "src_a", "clips.pt"), weights_only=False)
        dup_path = os.path.join(raw, "c0dup.mp4")
        open(dup_path, "wb").write(b"")
        blob["paths"].insert(1, dup_path)
        blob["stack"] = torch.cat([blob["stack"][0:1], blob["stack"]], dim=0)
        torch.save(blob, os.path.join(tmp, "src_a", "clips.pt"))
        with open(os.path.join(tmp, "src_a", "stats.json")) as f:
            cached = json.load(f)
        cached["paths"].insert(1, dup_path)
        cached["stats"].insert(1, dict(cached["stats"][0], path=dup_path))
        with open(os.path.join(tmp, "src_a", "stats.json"), "w") as f:
            json.dump(cached, f)
        # 指纹函数本身：同张量同指纹，扰动后不同指纹
        x = blob["stack"][0]
        assert content_fingerprint(x) == content_fingerprint(x.clone())
        assert content_fingerprint(x) != content_fingerprint(x + 0.5)

        ds_on = RealVideoDataset(tmp, MixConfig(weights={"src_a": 1.0}, dedup=True),
                                 RealDataConfig(T=2, H=4, W=4), verbose=False)
        assert len(ds_on.clips) == 4  # 5 - 1 重复
        assert ds_on.report["n_dups_removed"] == 1
        ds_off = RealVideoDataset(tmp, MixConfig(weights={"src_a": 1.0}, dedup=False),
                                  RealDataConfig(T=2, H=4, W=4), verbose=False)
        assert len(ds_off.clips) == 5  # 关闭去重则全保留


def test_real_pretrain_if_available():
    """真实数据上的流匹配预训练微型实跑（训练阶段关联的测试内取证）。"""
    if not os.path.exists(os.path.join(ROOT, "manifest.json")):
        print("SKIP test_real_pretrain_if_available: 移动硬盘数据集不在盘")
        return
    ds = RealVideoDataset(ROOT, MixConfig.from_json(MIX), RealDataConfig(T=8, H=32, W=32), verbose=False)
    m = TinyVideoDenoiser(model_channels=8, cond_dim=7)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    gen = torch.Generator().manual_seed(0)
    for _ in range(3):
        x0, cond = ds.sample_batch(4, torch.device("cpu"), gen)
        loss, _ = flow.fm_loss(m, x0, cond, generator=gen)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        assert loss.item() == loss.item()  # finite