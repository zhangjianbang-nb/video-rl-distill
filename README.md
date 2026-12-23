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

# 1) 单元测试（26/26：含量化 fake-quant/STE、去重与真实数据层、Wan backbone 测试）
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

# 4) 量化感知训练（QAT）：fp32 主权重 + int8 fake-quant(STE) 感知微调，ckpt 内嵌量化配置
PYTHONPATH=src /Users/whu/ComfyUI/venv/bin/python -m video_rl_distill.cli qat  --config configs/toy.json --ckpt outputs/pretrain.pt
PYTHONPATH=src /Users/whu/ComfyUI/venv/bin/python -m video_rl_distill.cli eval --config configs/toy.json --ckpt outputs/qat.pt --quant

# 5) 真实数据（移动硬盘 /Volumes/whu/datasets，公开源收集→筛选→配比→训练零改动接入）
PYTHONPATH=src /Users/whu/ComfyUI/venv/bin/python tools/collect_data.py --root /Volumes/whu/datasets
PYTHONPATH=src /Users/whu/ComfyUI/venv/bin/python -m video_rl_distill.cli data-report --config configs/real.json
PYTHONPATH=src /Users/whu/ComfyUI/venv/bin/python -m video_rl_distill.cli pretrain    --config configs/real.json
PYTHONPATH=src /Users/whu/ComfyUI/venv/bin/python -m video_rl_distill.cli qat         --config configs/real.json --ckpt outputs/real/pretrain.pt
PYTHONPATH=src /Users/whu/ComfyUI/venv/bin/python -m video_rl_distill.cli eval        --config configs/real.json --ckpt outputs/real/qat.pt --quant

# 6) Wan2.1-T2V-1.3B 真 backbone smoke（synthetic 零依赖；real 需移动硬盘权重，forward-only）
PYTHONPATH=src /Users/whu/ComfyUI/venv/bin/python tools/wan_smoke.py --mode synthetic
PYTHONPATH=src /Users/whu/ComfyUI/venv/bin/python tools/wan_smoke.py --mode real --weights /Volumes/whu/models-video-rl-20261223/wan2.1-t2v-1.3b
```

demo 产物：`outputs/demo/{demo_metrics.json, grid_*.png, sample_*.gif, *.pt}`；
真实数据产物：`outputs/real/{data_report.json, data_qc_report.json, pretrain.pt, qat.pt, grid_*.png, sample_*.gif, eval_*.json}`。

## 目录

```
src/video_rl_distill/
  flow.py             rectified flow 约定与恒等式（x0/score/dmd_weight/sample_t）
  data.py             玩具视频数据集 + 条件布局 + 运动/颜色统计量
  realdata.py         真实数据层：PyAV 解码→统计→筛选→指纹去重→多源配比，drop-in 替换 ToyVideoDataset
  quant.py            QAT：int8 fake-quant + STE，手术替换 Conv3d/Linear（state_dict 与 fp32 互通）
  model.py            TinyVideoDenoiser（3D CNN，DiT 同签名）
  wan_backbone.py     Wan2.1-T2V-1.3B 纯 torch DiT + 官方 safetensors loader（键位严格校验，meta-init 低峰值）
  samplers.py         sample_ode / sample_ode_grad / sample_sde（含 logp）/ gaussian_logp
  rewards.py          CompositeReward：运动跟随/调色板跟随/时间相干/锐度，z-score + tanh 软截断
  methods/flow_grpo.py  Flow-GRPO 训练器
  methods/dmd.py        DMD 训练器（weight_mode: standard/squared）
  methods/pcm.py        PCM 训练器
  train.py              run_pretrain / run_rl / run_distill / run_qat + RunConfig
  eval.py               固定评估集指标 + 网格图/GIF
  cli.py                pretrain/rl/distill/eval/demo/qat/data-report 子命令
tools/collect_data.py   公开数据集收集（HF API + sha256 幂等 + tar 消毒解压，纯标准库）
tools/wan_smoke.py      Wan backbone smoke：synthetic（零依赖）/ real（真权重 forward-only，RSS 红线守卫）
tests/                  run_all.py 串联 26 个测试（数学/采样/训练器/端到端/量化/去重/真实数据/Wan）
configs/                toy.json（小）、demo.json（演示）、real.json（真实数据）、data_mix.json（配比）
docs/REPORT.md          调研报告 + 推导附录 + 评审 + 实验证据
outputs/                 运行产物（demo_metrics*.json 各版本、grid、gif、ckpt、data_report.json）
```

## 真实数据层（realdata.py）

数据统一收集到移动硬盘 `/Volumes/whu/datasets/<source>/`（用户令 2026-12-23），本层在其上做
**解码 → 筛选 → 去重 → 配比 → 训练接入**五步，`RealVideoDataset` 与 `ToyVideoDataset` 接口同形
（`sample_batch/sample_conditions/calibrate` + `.cfg.T/H/W/n_palettes`、`.motion_gain`、
`.palette_target`），因此 pretrain/rl/distill/eval/qat **零改动**切换真实数据。

- **解码**：PyAV 读 mp4/avi/mkv → 均匀采 T 帧 → 双线性缩放 H×W → 像素归一 [-1,1]；
  解码结果缓存 `<source>/clips.pt`（505 clip ≈ 50MB，二次运行秒级）；
- **筛选**：逐 clip 统计运动幅度/锐度/帧数，按 `configs/data_mix.json` 阈值淘汰静止/糊/过短
  （阈值依实测分位数定，当前两源实测分布干净 → 零淘汰，阈值作为防线保留）；
- **去重**：内容指纹（下采样量化到 0.1）跨源去重——实测抓到 2 份「下载兜底平铺副本 vs
  tar 解压嵌套版」同内容重复，剔除后复核 0 组残留；剔除清单进 `data_qc_report.json`；
- **质检**：`data-report` 额外产出 `data_qc_report.json`——采集核对（manifest vs 磁盘）、
  清洗明细（解码失败/帧数不足/筛选淘汰清单）、质量分布分位数、重复检测、配比实现；
- **配比**：按 weights 对各源加权采样（源内均匀），`stats_report` 报告实现抽样占比；
- **条件派生（如实披露）**：真实 clip 无指令条件，cond 由 clip 统计派生——palette one-hot =
  最近玩具调色板（色彩族代理）、speed_norm = 实测运动映射到 [0.05,0.35]、cosθ/sinθ=0；
  `calibrate()` 在真实 clip 上重标 motion_gain/palette_target，奖励自标定框架原样工作。

## 量化感知训练（quant.py）

int8 对称 fake-quant + STE（`q = w + (q−w).detach()`），逐输出通道或逐张量 scale = max|w|/127。
手术替换 Conv3d/Linear 为 FakeQuant 包装器且**接管同一 Parameter 对象** → state_dict 键与 fp32
模型完全一致，checkpoint 互通；GroupNorm/bias/激活保持 fp；训练时主权重 fp32（master），
每次前向重算量化网格——规避 bf16 主权重下小更新被 ulp 量化的历史坑。`run_qat` 产出内嵌
QuantConfig 的 ckpt，`eval --quant` 按同一配置重建量化前向做前后对比。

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
其中 Wan 路线已落地为代码并经真权重取证（§6.1）：`wan_backbone.py` 加载官方 Wan2.1-T2V-1.3B
（825 tensors / 1.42B 参数，键位严格校验），4 步 Euler 前向数值有限、|v| 随 t→0 单调下降，
Mac CPU bf16 峰值 RSS 1104MB；文本条件暂为随机占位（umT5 未加载），forward-only 无训练步——
真模型训练/生成需 4090 级显存授权，如实披露见 REPORT §6.1/§7。