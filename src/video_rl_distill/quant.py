"""量化感知训练（QAT）：fake-quant（对称 int8）+ straight-through estimator。

设计（与仓库 fp32 主权重铁律一致）：
  - 主权重永远是 fp32（Conv3d/Linear 的 weight Parameter 本身）；
  - 前向时把权重 fake-quant 到 int8 网格（对称、per-tensor 或 per-output-channel），
    量化算子用 STE：q = round(clamp(w/s, ±qmax))·s，反向梯度按恒等传回 w
    （q = w + (q - w).detach()），训练即「量化感知」：权重移动会改变量化网格；
  - GroupNorm / bias / 嵌入投影外的激活不量化（标准 QAT 实践：norm 与偏置留 fp）。

手术式替换：apply_fake_quant(model, cfg) 把模型里的 Conv3d/Linear 原地换成
FakeQuantConv3d/FakeQuantLinear——包装模块直接接管原模块的 weight/bias Parameter
（同一对象，非拷贝），因此 state_dict 键名与 fp32 模型完全一致、checkpoint
互通；量化只在 forward 时按当前 fp32 权重现算。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class QuantConfig:
    bits: int = 8                  # 量化位宽（对称有符号 → qmax = 2^(bits-1) - 1 = 127）
    granularity: str = "channel"   # channel = 每输出通道一个 scale；tensor = 整个张量一个 scale
    symmetric: bool = True         # 对称量化（零点是 0）；非对称未实现（如实披露）


def _qmax(cfg: QuantConfig) -> int:
    if not cfg.symmetric:
        raise NotImplementedError("仅支持对称量化（symmetric=True）")
    return 2 ** (cfg.bits - 1) - 1


def weight_scale(w: torch.Tensor, cfg: QuantConfig) -> torch.Tensor:
    """量化步长 s = max|w| / qmax，按 granularity 逐通道或整张量。"""
    qmax = _qmax(cfg)
    if cfg.granularity == "channel":
        s = w.detach().abs().flatten(1).amax(dim=1) / qmax  # (out_channels,)
    elif cfg.granularity == "tensor":
        s = w.detach().abs().amax() / qmax
    else:
        raise ValueError(f"unknown granularity: {cfg.granularity}")
    return s.clamp_min(1e-8)


def fake_quant_weight(w: torch.Tensor, cfg: QuantConfig) -> torch.Tensor:
    """fake-quant（STE）：前向落到 int8 网格，反向梯度恒等传回 fp32 主权重。"""
    s = weight_scale(w, cfg)
    if cfg.granularity == "channel":
        sv = s.view(-1, *([1] * (w.dim() - 1)))
    else:
        sv = s
    q = torch.round(w / sv).clamp(-_qmax(cfg), _qmax(cfg)) * sv
    return w + (q - w).detach()


class FakeQuantConv3d(nn.Module):
    """Conv3d 的 fake-quant 包装：接管原模块的 weight/bias（同一 Parameter 对象）。"""

    def __init__(self, orig: nn.Conv3d, cfg: QuantConfig):
        super().__init__()
        self.weight = orig.weight
        self.bias = orig.bias
        self.stride = orig.stride
        self.padding = orig.padding
        self.dilation = orig.dilation
        self.groups = orig.groups
        self.quant = cfg

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = fake_quant_weight(self.weight, self.quant)
        return F.conv3d(x, w, self.bias, self.stride, self.padding, self.dilation, self.groups)


class FakeQuantLinear(nn.Module):
    """Linear 的 fake-quant 包装（同上，接管原 Parameter）。"""

    def __init__(self, orig: nn.Linear, cfg: QuantConfig):
        super().__init__()
        self.weight = orig.weight
        self.bias = orig.bias
        self.quant = cfg

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = fake_quant_weight(self.weight, self.quant)
        return F.linear(x, w, self.bias)


def _count_quantizable(model: nn.Module) -> int:
    return sum(1 for m in model.modules() if isinstance(m, (nn.Conv3d, nn.Linear)))


def apply_fake_quant(model: nn.Module, cfg: QuantConfig) -> nn.Module:
    """原地把 model 中所有 Conv3d/Linear 替换为 fake-quant 包装（返回同一对象）。

    包装模块接管原 Parameter 对象，state_dict 键与替换前完全一致；
    重复调用幂等（已是 FakeQuant 的模块跳过）。
    """
    targets = [(name, m) for name, m in model.named_modules()
               if isinstance(m, (nn.Conv3d, nn.Linear)) and not isinstance(m, (FakeQuantConv3d, FakeQuantLinear))]
    id2new = {id(m): (FakeQuantConv3d(m, cfg) if isinstance(m, nn.Conv3d) else FakeQuantLinear(m, cfg))
              for _, m in targets}
    for mod in model.modules():
        for cname, child in list(mod.named_children()):
            nid = id(child)
            if nid in id2new:
                setattr(mod, cname, id2new[nid])
    return model


def quantized_module_summary(model: nn.Module) -> dict:
    """模型中 fake-quant 模块统计（用于 ckpt extra / 报告）。"""
    conv = sum(1 for m in model.modules() if isinstance(m, FakeQuantConv3d))
    lin = sum(1 for m in model.modules() if isinstance(m, FakeQuantLinear))
    return {"fake_quant_conv3d": conv, "fake_quant_linear": lin}


def save_ckpt_with_quant(path: str, model: nn.Module, cfg, extra: dict | None = None, quant: QuantConfig | None = None) -> str:
    """保存带量化配置的 checkpoint（model 权重始终是 fp32 master）。"""
    import os
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        "model": model.state_dict(),
        "config": asdict(cfg),
        "quant": asdict(quant) if quant else None,
        "extra": extra or {},
    }, path)
    return path