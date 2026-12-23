"""奖励函数与数据集测试。"""
import torch

from video_rl_distill.data import ToyVideoDataset, ToyDataConfig, motion_magnitude
from video_rl_distill.rewards import CompositeReward, laplacian_variance, temporal_jerk


def test_motion_magnitude():
    x = torch.zeros(2, 8, 3, 16, 16)
    x[:, 1:] = 0.5  # 帧 1..7 为 0.5，帧 0 为 0：只有第一个帧间差非零
    m = motion_magnitude(x)
    assert m.shape == (2,)
    # 7 个帧间差中仅第一个 = 0.5，其余 0 → 均值 0.5/7
    assert torch.allclose(m, torch.full((2,), 0.5 / 7), atol=1e-5), "motion_magnitude 计算错误"
    print("PASS test_motion_magnitude")


def test_laplacian_and_jerk():
    # 清晰 vs 模糊：白噪声方差 > 平滑棋盘方差
    torch.manual_seed(0)
    sharp = torch.randn(1, 4, 3, 32, 32)
    # 模糊 = 空间 4×4 平均池化后 nearest 上采样回原尺寸（块状化）
    import torch.nn.functional as F
    flat = sharp.reshape(12, 1, 32, 32)
    blurry = F.interpolate(F.avg_pool2d(flat, 4), scale_factor=4, mode="nearest").reshape(1, 4, 3, 32, 32)
    lv = laplacian_variance(sharp).item()
    lb = laplacian_variance(blurry).item()
    assert lv > lb, f"清晰视频 Laplacian 方差应更大: {lv} vs {lb}"
    # 抖动 vs 平滑
    jerk = temporal_jerk(sharp).item()
    smooth = temporal_jerk(sharp[:, :1].repeat(1, 4, 1, 1, 1)).item()
    assert jerk > smooth, "抖动视频的 temporal_jerk 应更大"
    print(f"PASS test_laplacian_and_jerk (sharp={lv:.3f} blurry={lb:.3f})")


def test_dataset_and_composite_reward():
    cfg = ToyDataConfig(T=4, H=16, W=16)
    ds = ToyVideoDataset(cfg)
    ds.calibrate(torch.device("cpu"))
    reward = CompositeReward(ds, calib_seed=123)
    x, cond = ds.sample_batch(4, torch.device("cpu"))
    assert x.shape == (4, 4, 3, 16, 16) and cond.shape == (4, 7)
    assert (x >= -1.001).all() and (x <= 1.001).all(), "像素范围越界"
    r, comps = reward(x, cond)
    assert r.shape == (4,) and torch.isfinite(r).all(), "奖励非有限值"
    # 奖励与真值同分布时应接近 0 附近（z-score 自校准量纲）
    # 防 reward hacking：任意输入（含纯噪声）奖励有界 |r| <= 3 * Σw = 8.1
    bound = 3.0 * (reward.cfg.w_motion + reward.cfg.w_color + reward.cfg.w_smooth + reward.cfg.w_sharp)
    noise = torch.randn(4, 4, 3, 16, 16)
    r_noise, _ = reward(noise, cond)
    assert (r_noise.abs() <= bound + 1e-4).all(), f"奖励越界（reward hacking 防线失效）: {r_noise}"
    print(f"PASS test_dataset_and_composite_reward (reward mean={r.mean():.3f}, std={r.std():.3f}, noise bound ok)")


if __name__ == "__main__":
    test_motion_magnitude()
    test_laplacian_and_jerk()
    test_dataset_and_composite_reward()
