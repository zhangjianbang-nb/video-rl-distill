"""QAT 模块测试：fake-quant 网格界 / STE 梯度恒等 / 手术替换与 state_dict 兼容 / 微型量化训练。"""
import torch

from video_rl_distill import flow
from video_rl_distill.data import ToyVideoDataset
from video_rl_distill.model import TinyVideoDenoiser
from video_rl_distill.quant import (
    FakeQuantConv3d,
    FakeQuantLinear,
    QuantConfig,
    apply_fake_quant,
    fake_quant_weight,
    weight_scale,
)


def test_fake_quant_grid_bound():
    """量化结果落在 int8 网格上，且误差 ≤ 半个步长（tensor/channel 两种粒度）。"""
    torch.manual_seed(0)
    w = torch.randn(4, 3, 3, 3, 3)
    for gran in ("tensor", "channel"):
        cfg = QuantConfig(bits=8, granularity=gran)
        q = fake_quant_weight(w, cfg)
        s = weight_scale(w, cfg)
        sv = s.view(-1, *([1] * (w.dim() - 1))) if gran == "channel" else s
        assert (q - w).abs().max().item() <= (sv / 2).max().item() + 1e-6
        grid = q / sv
        assert torch.allclose(grid, grid.round(), atol=1e-4)
        assert grid.abs().max().item() <= 127 + 1e-6


def test_ste_gradient_passes_identity():
    """STE：前向量化、反向梯度恒等传回（d q/d w = 1 → grad = dL/dq = 2q，在量化值处取值）。"""
    torch.manual_seed(0)
    w = torch.randn(3, 3, 3, requires_grad=True)
    q = fake_quant_weight(w, QuantConfig(bits=8, granularity="tensor"))
    q.pow(2).sum().backward()
    assert torch.allclose(w.grad, 2 * q.detach(), atol=1e-6)


def test_surgery_and_state_dict_compat():
    """手术替换：Conv3d/Linear 全换 FakeQuant 包装；state_dict 键与 fp32 模型一致；梯度到主权重。"""
    torch.manual_seed(0)
    m = TinyVideoDenoiser(model_channels=8)
    keys_before = set(m.state_dict())
    n_before = sum(1 for mod in m.modules() if isinstance(mod, (torch.nn.Conv3d, torch.nn.Linear)))
    apply_fake_quant(m, QuantConfig())
    assert set(m.state_dict()) == keys_before  # 键名不变 → checkpoint 互通
    n_after = sum(1 for mod in m.modules() if isinstance(mod, (FakeQuantConv3d, FakeQuantLinear)))
    assert n_before > 0 and n_after == n_before
    x = torch.randn(2, 4, 3, 16, 16)  # T≥4：模型上采样 skip 对齐要求（与 test_model 同）
    out = m(x, torch.rand(2), torch.randn(2, 7))
    assert out.shape == x.shape
    out.pow(2).mean().backward()
    g = dict(m.named_parameters())["conv_in.weight"].grad
    assert g is not None and g.abs().sum().item() > 0
    # 幂等：重复 apply 不再替换
    apply_fake_quant(m, QuantConfig())
    assert sum(1 for mod in m.modules() if isinstance(mod, (torch.nn.Conv3d, torch.nn.Linear))) == 0


def test_qat_micro_train():
    """微型 QAT 训练：量化前向的流匹配损失可反传、权重更新、损失有限。"""
    torch.manual_seed(0)
    m = TinyVideoDenoiser(model_channels=8)
    apply_fake_quant(m, QuantConfig(bits=8, granularity="channel"))
    ds = ToyVideoDataset()
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    gen = torch.Generator().manual_seed(0)
    before = [p.detach().clone() for p in m.parameters()]
    losses = []
    for _ in range(5):
        x0, cond = ds.sample_batch(4, torch.device("cpu"), gen)
        loss, _ = flow.fm_loss(m, x0, cond, generator=gen)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert all(l == l and abs(l) < float("inf") for l in losses)
    changed = sum(1 for a, b in zip(before, m.parameters()) if not torch.equal(a, b.detach()))
    assert changed > 0  # 主权重确实被更新（量化感知在动）