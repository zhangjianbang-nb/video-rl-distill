"""模型形状/梯度/确定性测试。"""
import torch

from video_rl_distill.model import TinyVideoDenoiser, count_parameters


def test_forward_backward():
    torch.manual_seed(0)
    m = TinyVideoDenoiser(cond_dim=7, model_channels=16)
    x = torch.randn(2, 4, 3, 16, 16)
    t = torch.rand(2)
    c = torch.rand(2, 7)
    v = m(x, t, c)
    assert v.shape == x.shape, f"输出形状错误: {v.shape}"
    loss = v.pow(2).mean()
    loss.backward()
    assert all(p.grad is not None for p in m.parameters()), "存在无梯度参数"
    assert count_parameters(m) > 0
    print(f"PASS test_forward_backward (params={count_parameters(m):,})")


def test_determinism():
    torch.manual_seed(42)
    m = TinyVideoDenoiser(cond_dim=7, model_channels=16)
    x = torch.randn(1, 4, 3, 16, 16)
    t = torch.rand(1)
    c = torch.rand(1, 7)
    m.eval()
    with torch.no_grad():
        v1 = m(x, t, c)
        v2 = m(x, t, c)
    assert torch.allclose(v1, v2), "eval 模式下前向不确定"
    print("PASS test_determinism")


if __name__ == "__main__":
    test_forward_backward()
    test_determinism()
