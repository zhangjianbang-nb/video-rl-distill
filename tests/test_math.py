"""flow.py 数学恒等式测试（用解析后验验证，不依赖训练）。"""
import torch

from video_rl_distill import flow


def test_identities_point_mass():
    """p_data = δ(x0=μ) 时：x_t ~ N((1-t)μ, t²I)，v(x_t) = (x_t - μ)/t，
    score(x_t) = ((1-t)μ - x_t)/t²。验证框架派生公式与之吻合。"""
    torch.manual_seed(0)
    mu = torch.tensor([0.3, -0.2, 0.7])
    t = torch.tensor([0.37])
    x1 = torch.randn(1, 3)
    x_t = (1 - t) * mu + t * x1  # (1, 3)
    v_analytic = (x_t - mu) / t  # 解析速度
    # 1) x0 反推
    x0_hat = flow.x0_from_velocity(x_t, v_analytic, t)
    assert torch.allclose(x0_hat, mu.expand_as(x0_hat), atol=1e-5), "x0_from_velocity 错误"
    # 2) score 公式
    s_frame = flow.score_from_velocity(x_t, v_analytic, t)
    s_analytic = ((1 - t) * mu - x_t) / t ** 2
    assert torch.allclose(s_frame, s_analytic, atol=1e-5), "score_from_velocity 错误"
    print("PASS test_identities_point_mass")


def test_interpolate_and_target():
    torch.manual_seed(1)
    x0 = torch.randn(4, 2, 3)
    x1 = torch.randn(4, 2, 3)
    t = torch.rand(4)
    x_t = flow.interpolate(x0, x1, t)
    tt = t.view(-1, 1, 1)
    assert torch.allclose(x_t, (1 - tt) * x0 + tt * x1)
    v = flow.velocity_target(x0, x1)
    assert torch.allclose(v, x1 - x0)
    # dx_t/dt 数值验证：x_t(t+eps) - x_t(t-eps) / 2eps ≈ v
    eps = 1e-3
    xp = flow.interpolate(x0, x1, (t + eps).clamp_max(1.0))
    xm = flow.interpolate(x0, x1, (t - eps).clamp_min(0.0))
    num = (xp - xm) / (2 * eps)
    assert torch.allclose(num, v, atol=1e-4), "速度目标与插值导数不一致"
    print("PASS test_interpolate_and_target")


def test_dmd_weight():
    t = torch.tensor([0.01, 0.1, 0.5, 0.9, 0.99])
    for mode in ("standard", "squared"):
        w = flow.dmd_weight(t, mode)
        assert (w > 0).all(), f"dmd_weight({mode}) 应为正"
        assert (w[0] > w[1]).all() and (w[1] > w[2]).all(), f"w(t) {mode} 应随 t 递减"
        assert w.max().item() <= 1e3 + 1e-6 and w.min().item() >= 1e-2 - 1e-6, f"w(t) {mode} 截断范围错误"
    # standard=(1-t)/t 在 t=0.5 为 1；squared 额外带 (1-t) 因子为 0.5
    assert torch.allclose(flow.dmd_weight(torch.tensor([0.5]), "standard"), torch.tensor([1.0]), atol=1e-6)
    assert torch.allclose(flow.dmd_weight(torch.tensor([0.5]), "squared"), torch.tensor([0.5]), atol=1e-6)
    print("PASS test_dmd_weight")


def test_sample_t():
    t = flow.sample_t(1000, torch.device("cpu"), torch.float32, "logit-normal", 0.0, 1.0)
    assert t.shape == (1000,) and (t >= 0).all() and (t <= 1).all()
    t2 = flow.sample_t(1000, torch.device("cpu"), torch.float32, "uniform", 0.1, 0.9)
    assert (t2 >= 0.1).all() and (t2 <= 0.9).all()
    print("PASS test_sample_t")


if __name__ == "__main__":
    test_identities_point_mass()
    test_interpolate_and_target()
    test_dmd_weight()
    test_sample_t()
