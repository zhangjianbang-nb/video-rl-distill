# video-rl-distill：视频扩散/流匹配模型的「强化学习 × 少步蒸馏」最小可运行管线

后训练两件事在一个仓库里串起来跑通：

1. **RL 对齐**：Flow-GRPO（ODE→SDE 高斯策略 + 组相对优势 + PPO-clip + 解析 KL 正则）；
2. **少步蒸馏**：DMD（真实/fake score 网梯度信号 + 在线 fake 网 + 回归锚）与 PCM（相位一致性）。

管线顺序：`pretrain → rl (Flow-GRPO) → distill (DMD 或 PCM) → eval`，两条串联路线（先 RL 后蒸馏 /
先蒸馏后 RL）都支持。数据为玩具「运动光斑」视频（`data.py`，条件 = palette one-hot + 速度 + 方向角），
模型为 0.2–0.5M 参数 3D CNN 去噪器，但 `forward(x, t, cond)` 接口与真实 DiT（Wan / HunyuanVideo / LTX）
一致——换 backbone 换的是加载器，不是训练循环。

调研报告、公式推导附录、ChatGPT 外部评审结论、实验证据见 **[docs/REPORT.md](docs/REPORT.md)**。

## 快速开始

无需安装任何包；用现成的 torch 环境（本机为 ComfyUI venv，torch 2.15，CPU 可跑全管线）：

```bash
cd /Users/whu/workspace/ai_workspace/video-rl-distill-20261222

# 1) 单元测试（15/15）
PYTHONPATH=src /Users/whu/ComfyUI/venv/bin/python tests/run_all.py

# 2) 端到端 demo：预训练 → Flow-GRPO → DMD 蒸馏 → 评估 + 网格图/GIF（CPU 约 12 分钟）
PYTHONPATH=src /Users/whu/ComfyUI/venv/bin/python -m video_rl_distill.cli demo \
    --config configs/demo.json --out outputs/demo

# 3) 分阶段（可任意串联，例如先蒸馏后 RL）
PYTHONPATH=src /Users/whu/ComfyUI/venv/bin/python -m video_rl_distill.cli pretrain --config configs/toy.json
PYTHONPATH=src /Users/whu/ComfyUI/venv/bin/python -m video_rl_distill.cli rl       --config configs/toy.json --ckpt outputs/pretrain.pt
PYTHONPATH=src /Users/whu/ComfyUI/venv/bin/python -m video_rl_distill.cli distill  --config configs/toy.json --ckpt outputs/rl.pt --method dmd
PYTHONPATH=src /Users/whu/ComfyUI/venv/bin/python -m video_rl_distill.cli distill  --config configs/toy.json --ckpt outputs/rl.pt --method pcm
PYTHONPATH=src /Users/whu/ComfyUI/venv/bin/python -m video_rl_distill.cli eval     --config configs/toy.json --ckpt outputs/student_dmd.pt --steps 2
```

demo 产物：`outputs/demo/{demo_metrics.json, grid_*.png, sample_*.gif, *.pt}`。

## 目录

```
src/video_rl_distill/
  flow.py             rectified flow 约定与恒等式（x0/score/dmd_weight/sample_t）
  data.py             玩具视频数据集 + 条件布局 + 运动/颜色统计量
  model.py            TinyVideoDenoiser（3D CNN，DiT 同签名）
  samplers.py         sample_ode / sample_ode_grad / sample_sde（含 logp）/ gaussian_logp
  rewards.py          CompositeReward：运动跟随/调色板跟随/时间相干/锐度，z-score + tanh 软截断
  methods/flow_grpo.py  Flow-GRPO 训练器
  methods/dmd.py        DMD 训练器（weight_mode: standard/squared）
  methods/pcm.py        PCM 训练器
  train.py              run_pretrain / run_rl / run_distill + RunConfig
  eval.py               固定评估集指标 + 网格图/GIF
  cli.py                pretrain/rl/distill/eval/demo 子命令
tests/                  run_all.py 串联 15 个测试（数学/采样/训练器/端到端）
configs/                toy.json（小）、demo.json（端到端演示）
docs/REPORT.md          调研报告 + 推导附录 + 评审 + 实验证据
outputs/                 运行产物（demo_metrics*.json 各版本、grid、gif、ckpt）
```

## 关键设计取舍（踩坑记录）

- **奖励有界化**：各分量相对真值标定分布做 z-score 后 `3·tanh(z/3)` 软截断。硬截断曾在初始模型
  全分量越界时使组内奖励恒等 → GRPO 优势恒 0 → RL 学不动；不截断时噪声输出的锐度分量可达真值
  分布数百 σ → reward hacking（v1 跑崩实录见 `outputs/demo_metrics_v1_reward_hacking.json`）。
- **GRPO 退化组守卫**：组内奖励方差 ≈0 时优势置 0，否则 `(R-mean)/(std+1e-6)` 会把数值噪声放大成
  巨优势（v2 跑崩实录见 `outputs/demo_metrics_v2_clamp_saturation.json`）。
- **KL 惩罚必须带梯度**：Flow-GRPO 的对参考模型 KL 若放在 `no_grad` 里只是常数，正则失效（v2 bug）。
- **DMD 权重**：默认 `standard = (1-t)/t`（DMD score 差经 RF 恒等式的标准转换系数）；`squared =
  (1-t)²/t` 仅作消融。依据：ChatGPT 外部评审（REPORT §4.5）。
- **bf16/主权重**：上真模型时主权重必须 fp32 master + autocast（bf16 主权重下小 lr 更新被 ulp 量化）。

## 已知简化

玩具数据与 0.2–0.5M 小模型（验证管线正确性，不验证真实视频质量）；DMD2 的 GAN 项与完整 two
time-scale 未实现；PCM 用前向插值近似教师轨迹；奖励为几何/统计分量而非外部美学模型；像素空间无 VAE。
完整清单见 REPORT §7。

## 上真模型

REPORT §6 给了 Wan / HunyuanVideo / LTX 的换 backbone 路线、LoRA/显存预算与 RL/蒸馏串联顺序建议。