"""Wan2.1-T2V DiT backbone：官方权重键位 + 纯 torch 实现 + 低峰值 loader。

权重来源：官方 Wan-AI/Wan2.1-T2V-1.3B 发布（diffusion_pytorch_model.safetensors，
825 tensors bf16）。结构按官方 wan/modules/model.py 移植（本机参照实现：
ComfyUI comfy/ldm/wan/model.py），剥掉全部 ComfyUI 运行时/量化/patch 钩子，
只保留数学等价部分：

- patch_embedding: Conv3d(in_dim, dim, kernel=stride=patch_size=(1,2,2))
- 时间路径: sinusoidal(freq_dim) -> Linear(freq_dim,dim) -> SiLU -> Linear(dim,dim)
  -> time_projection: SiLU -> Linear(dim, 6*dim) -> unflatten(6,dim) 作逐块 AdaLN
- blocks.N: norm1(LN 无仿射) -> AdaLN modulate -> self_attn(QK RMSNorm + 3D rope，
  相邻对 2x2 实旋转) -> gate -> norm3(LN 有仿射) -> cross_attn(QK RMSNorm 无 rope)
  -> 残差 -> norm2(LN 无仿射) -> AdaLN modulate -> ffn(Linear,GELU(tanh),Linear) -> gate
- head: LN 无仿射 -> AdaLN modulate -> Linear(dim, prod(patch)*out_dim) -> unpatchify

接口与管线 `forward(x, t, cond)` 同签名：
  x:    (B, in_dim, F, H, W) latent（VAE 编码后的像素空间）
  t:    (B,) flow 时间 [0,1]（repo 约定 x_t=(1-t)x0+t*x1；内部 ×1000 为官方 t 尺度）
  cond: (B, L, text_dim) 文本嵌入（umT5-xxl 输出；smoke 可用随机占位）
返回速度 v = dx/dt = x1 - x0（与 flow.py target 同约定）。

load_wan_dit(): meta device 建骨架（避免 fp32 全量副本峰值），再逐 tensor
assign 官方 safetensors（bf16 原样进内存），峰值 ≈ bf16 权重本身（~2.8G）。
"""
import json
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F


def sinusoidal_embedding_1d(dim, position):
    """官方 sinusoidal_embedding_1d：position (N,) -> (N, dim)。"""
    assert dim % 2 == 0
    half = dim // 2
    position = position.to(torch.float32)
    sinusoid = torch.outer(
        position,
        torch.pow(10000, -torch.arange(half, device=position.device).to(position.dtype) / half),
    )
    return torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)


def rope_rotation(pos, dim, theta=10000.0):
    """pos (..., N) -> (..., N, dim//2, 2, 2) 实旋转矩阵（相邻对 2D 旋转）。"""
    assert dim % 2 == 0
    half = dim // 2
    scale = torch.linspace(0, (dim - 2) / dim, steps=half, dtype=torch.float64, device=pos.device)
    omega = (1.0 / (theta ** scale)).to(pos.device)
    out = torch.einsum("...n,d->...nd", pos.to(torch.float32), omega)
    out = torch.stack([torch.cos(out), -torch.sin(out), torch.sin(out), torch.cos(out)], dim=-1)
    return out.reshape(*out.shape[:-1], 2, 2).to(torch.float32)


def apply_rope(x, freqs):
    """x (..., S, D)；freqs (1, L, 1, D//2, 2, 2)。相邻对旋转，返回同形状。"""
    x_ = x.to(freqs.dtype).reshape(*x.shape[:-1], -1, 1, 2)
    out = freqs[..., 0] * x_[..., 0]
    out = out.addcmul(freqs[..., 1], x_[..., 1])
    return out.reshape(x.shape)


class RMSNorm(nn.Module):
    """官方 qk-norm：x * rsqrt(mean(x^2)+eps) * weight（weight 形状 (dim,)）。"""

    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def _modulate(x, norm, shift, scale):
    return torch.addcmul(shift, norm(x), 1 + scale)


class SelfAttention(nn.Module):
    """self_attn / cross_attn 共用：q/k/v/o Linear + QK RMSNorm；self 带 rope。"""

    def __init__(self, dim, num_heads, eps=1e-6):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = RMSNorm(dim, eps)
        self.norm_k = RMSNorm(dim, eps)

    def forward(self, x, freqs=None, context=None):
        b, s = x.shape[0], x.shape[1]
        n, d = self.num_heads, self.head_dim
        dtype = self.q.weight.dtype
        if context is None:
            q = apply_rope(self.norm_q(self.q(x)).view(b, s, n, d), freqs).to(dtype)
            k = apply_rope(self.norm_k(self.k(x)).view(b, s, n, d), freqs).to(dtype)
            v = self.v(x).view(b, s, n, d)
        else:
            l2 = context.shape[1]
            q = self.norm_q(self.q(x)).view(b, s, n, d)
            k = self.norm_k(self.k(context)).view(b, l2, n, d)
            v = self.v(context).view(b, l2, n, d)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(b, s, self.dim)
        return self.o(out.to(dtype))


class AttentionBlock(nn.Module):
    def __init__(self, dim, ffn_dim, num_heads, eps=1e-6):
        super().__init__()
        self.dim = dim
        self.norm1 = nn.LayerNorm(dim, eps, elementwise_affine=False)
        self.self_attn = SelfAttention(dim, num_heads, eps)
        self.norm3 = nn.LayerNorm(dim, eps)  # cross_attn_norm=True（官方 t2v）
        self.cross_attn = SelfAttention(dim, num_heads, eps)
        self.norm2 = nn.LayerNorm(dim, eps, elementwise_affine=False)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim), nn.GELU(approximate="tanh"), nn.Linear(ffn_dim, dim)
        )
        self.modulation = nn.Parameter(torch.empty(1, 6, dim))

    def forward(self, x, e, freqs, context):
        # e: (B, 1, 6, dim)；modulation (1,6,dim) 广播相加后 unbind 成 6 份 (B,1,dim)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.modulation + e
        ).unbind(2)
        y = self.self_attn(_modulate(x, self.norm1, shift_msa, scale_msa), freqs=freqs)
        x = torch.addcmul(x, y, gate_msa)
        x = x + self.cross_attn(self.norm3(x), context=context)
        y = self.ffn(_modulate(x, self.norm2, shift_mlp, scale_mlp))
        return torch.addcmul(x, y, gate_mlp)


class Head(nn.Module):
    def __init__(self, dim, out_dim, patch_size, eps=1e-6):
        super().__init__()
        self.norm = nn.LayerNorm(dim, eps, elementwise_affine=False)
        self.head = nn.Linear(dim, math.prod(patch_size) * out_dim)
        self.modulation = nn.Parameter(torch.empty(1, 2, dim))

    def forward(self, x, e):
        # e: (B, 1, dim)；modulation (1,2,dim) 广播相加后 unbind 成 shift/scale
        shift, scale = (self.modulation + e.unsqueeze(2)).unbind(2)
        return self.head(_modulate(x, self.norm, shift, scale))


class WanDiT(nn.Module):
    """Wan2.1-T2V DiT；state_dict 键位与官方 safetensors 完全一致（825 tensors）。"""

    def __init__(
        self,
        dim=1536,
        ffn_dim=8960,
        num_heads=12,
        num_layers=30,
        freq_dim=256,
        text_dim=4096,
        in_dim=16,
        out_dim=16,
        patch_size=(1, 2, 2),
        eps=1e-6,
    ):
        super().__init__()
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.num_heads = num_heads
        self.freq_dim = freq_dim
        self.text_dim = text_dim
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.patch_size = tuple(patch_size)
        self.eps = eps
        self.patch_embedding = nn.Conv3d(
            in_dim, dim, kernel_size=self.patch_size, stride=self.patch_size
        )
        self.text_embedding = nn.Sequential(
            nn.Linear(text_dim, dim), nn.GELU(approximate="tanh"), nn.Linear(dim, dim)
        )
        self.time_embedding = nn.Sequential(
            nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim)
        )
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))
        self.blocks = nn.ModuleList(
            [AttentionBlock(dim, ffn_dim, num_heads, eps) for _ in range(num_layers)]
        )
        self.head = Head(dim, out_dim, self.patch_size, eps)
        d = dim // num_heads
        self.axes_dim = [d - 4 * (d // 6), 2 * (d // 6), 2 * (d // 6)]
        assert sum(self.axes_dim) == d and d % 2 == 0

    def rope_freqs(self, f, h, w, device):
        """latent 网格 (f,h,w) -> patch 网格坐标 -> (1, L, 1, d//2, 2, 2) 旋转矩阵。"""
        pt, ph, pw = self.patch_size
        tl, hl, wl = f // pt, h // ph, w // pw
        ids = torch.zeros(tl, hl, wl, 3, device=device, dtype=torch.float32)
        ids[..., 0] = torch.linspace(0, tl - 1, tl).reshape(-1, 1, 1)
        ids[..., 1] = torch.linspace(0, hl - 1, hl).reshape(1, -1, 1)
        ids[..., 2] = torch.linspace(0, wl - 1, wl).reshape(1, 1, -1)
        ids = ids.reshape(1, -1, 3)
        emb = torch.cat(
            [rope_rotation(ids[..., i], self.axes_dim[i]) for i in range(3)], dim=-3
        )
        return emb.unsqueeze(1).movedim(1, 2)

    def unpatchify(self, x, grid):
        c = self.out_dim
        u = x.view(x.shape[0], *grid, *self.patch_size, c)
        u = torch.einsum("bfhwpqrc->bcfphqwr", u)
        return u.reshape(x.shape[0], c, *[i * j for i, j in zip(grid, self.patch_size)])

    def forward(self, x, t, cond):
        b, _, f, h, w = x.shape
        x = x.to(self.patch_embedding.weight.dtype)
        freqs = self.rope_freqs(f, h, w, x.device)
        xs = self.patch_embedding(x)
        grid = tuple(xs.shape[2:])
        xs = xs.flatten(2).transpose(1, 2)
        ts = t.flatten().to(torch.float32) * 1000.0  # 官方 t 尺度（sigma*1000）
        e = self.time_embedding(
            sinusoidal_embedding_1d(self.freq_dim, ts).to(xs.dtype)
        ).reshape(b, 1, -1)
        e0 = self.time_projection(e).unflatten(2, (6, self.dim))
        ctx = self.text_embedding(cond.to(self.text_embedding[0].weight.dtype))
        for blk in self.blocks:
            xs = blk(xs, e0, freqs, ctx)
        xs = self.head(xs, e)
        return self.unpatchify(xs, grid)


def load_wan_dit(weights_dir, dtype=torch.bfloat16, device="cpu", verbose=True):
    """从官方发布目录加载 DiT：meta 建骨架 + safetensors 逐 tensor assign。

    键位严格校验：missing/unexpected 非空即 raise。峰值内存 ≈ bf16 权重本身。
    """
    with open(os.path.join(weights_dir, "config.json")) as fh:
        cfg = json.load(fh)
    with torch.device("meta"):
        model = WanDiT(
            dim=cfg.get("dim", 1536),
            ffn_dim=cfg.get("ffn_dim", 8960),
            num_heads=cfg.get("num_heads", 12),
            num_layers=cfg.get("num_layers", 30),
            freq_dim=cfg.get("freq_dim", 256),
            text_dim=cfg.get("text_dim", 4096),
            in_dim=cfg.get("in_dim", 16),
            out_dim=cfg.get("out_dim", 16),
        )
    from safetensors import safe_open

    st_path = os.path.join(weights_dir, "diffusion_pytorch_model.safetensors")
    sd = {}
    with safe_open(st_path, framework="pt", device="cpu") as f:
        fkeys = set(f.keys())
        mkeys = list(model.state_dict().keys())
        missing = [k for k in mkeys if k not in fkeys]
        unexpected = [k for k in fkeys if k not in set(mkeys)]
        if missing or unexpected:
            raise RuntimeError(
                f"key mismatch: missing={missing[:5]} unexpected={unexpected[:5]}"
            )
        for name in mkeys:
            t = f.get_tensor(name)
            if t.dtype != dtype:
                t = t.to(dtype)
            sd[name] = t.to(device)
    model.load_state_dict(sd, assign=True)
    model.eval()
    if verbose:
        n = sum(p.numel() for p in model.parameters())
        print(f"[wan] loaded {st_path}: {len(mkeys)} tensors, {n/1e9:.2f}B params, "
              f"dtype={next(model.parameters()).dtype}")
    return model