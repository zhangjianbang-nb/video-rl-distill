"""wan_backbone 单测：微型前向 + loader 往返 + rope 旋转正交/保范。"""
import json
import os
import tempfile

import torch

from video_rl_distill.wan_backbone import WanDiT, apply_rope, load_wan_dit, rope_rotation


def _tiny():
    m = WanDiT(dim=48, ffn_dim=96, num_heads=4, num_layers=2,
               freq_dim=32, text_dim=32)
    # modulation 是 torch.empty 未初始化（官方权重有值）；测试置零使 AdaLN 退化为纯残差
    with torch.no_grad():
        for p in m.parameters():
            if p.ndim == 3:
                p.zero_()
    return m


def _inputs(m):
    x = torch.randn(1, 16, 2, 8, 8)
    t = torch.tensor([0.37])
    ctx = torch.randn(1, 32, m.text_dim)
    return x, t, ctx


def test_wan_tiny_forward():
    torch.manual_seed(0)
    m = _tiny()
    x, t, ctx = _inputs(m)
    out = m(x, t, ctx)
    assert out.shape == x.shape, out.shape
    assert torch.isfinite(out).all()
    # 键位与官方 safetensors 命名一致
    sd = m.state_dict()
    assert sd["blocks.0.modulation"].shape == (1, 6, 48)
    assert sd["head.modulation"].shape == (1, 2, 48)
    assert "time_projection.1.weight" in sd
    assert "time_embedding.0.weight" in sd and "time_embedding.2.weight" in sd
    assert "text_embedding.0.weight" in sd and "text_embedding.2.weight" in sd
    # norm1/norm2/head.norm 无仿射 => 不应出现参数键
    assert not any(k.endswith("norm1.weight") or k.endswith("norm2.weight")
                   for k in sd)


def test_wan_loader_roundtrip():
    torch.manual_seed(0)
    m = _tiny()
    x, t, ctx = _inputs(m)
    ref = m(x, t, ctx)
    with tempfile.TemporaryDirectory() as d:
        cfg = {"dim": 48, "ffn_dim": 96, "num_heads": 4, "num_layers": 2,
               "freq_dim": 32, "text_dim": 32, "in_dim": 16, "out_dim": 16}
        with open(os.path.join(d, "config.json"), "w") as fh:
            json.dump(cfg, fh)
        from safetensors.torch import save_file
        save_file({k: v.detach().clone() for k, v in m.state_dict().items()},
                  os.path.join(d, "diffusion_pytorch_model.safetensors"))
        m2 = load_wan_dit(d, dtype=torch.float32, verbose=False)
        out = m2(x, t, ctx)
        assert torch.equal(out, ref), "loader 往返输出应逐位一致"


def test_wan_rope_rotation():
    pos = torch.arange(3, dtype=torch.float32).reshape(1, 3)
    freqs = rope_rotation(pos, 12)  # (1, 3, 6, 2, 2)
    # 旋转矩阵正交
    eye = torch.eye(2).expand_as(freqs)
    assert torch.allclose(freqs @ freqs.transpose(-1, -2), eye, atol=1e-5)
    # apply_rope 逐对保范（freqs 的 L 须等于 x 的 S）
    x = torch.randn(2, 3, 4, 12)
    y = apply_rope(x, freqs.unsqueeze(2))
    px = x.pow(2).reshape(*x.shape[:-1], 6, 2).sum(-1)
    py = y.pow(2).reshape(*y.shape[:-1], 6, 2).sum(-1)
    assert torch.allclose(px, py, atol=1e-5)