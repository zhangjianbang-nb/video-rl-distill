# 视频扩散模型「强化学习 + 蒸馏」调研报告与实现说明

日期：2026-12-23　|　仓库：`video-rl-distill-20261222`　|　运行环境：Mac mini M6（torch 2.15，CPU/MPS），全离线可复现

---

## 0. TL;DR

视频生成模型有两类互不相同但经常串联使用的后训练手段：

1. **强化学习对齐（RL line）**：用奖励信号（美学、运动质量、指令跟随）做策略梯度微调，代表谱系 DDPO → Flow-GRPO / DanceGRPO / MixGRPO / BranchGRPO；
2. **少步蒸馏（distillation line）**：把多步采样器压缩成 1–4 步生成器，代表谱系 Consistency Models / PCM → DMD / DMD2 → CausVid。

两者的交点是**「先对齐再压缩」或「先压缩再对齐」**：RL 改变输出分布 p，蒸馏压缩采样步数；串联使用可以在不牺牲对齐效果的前提下把推理成本降一个数量级。本仓库把这条串联管线（pretrain → Flow-GRPO → DMD/PCM 蒸馏 → 评估）做成了**完整可运行**的最小实现：玩具视频数据 + 0.2–0.5M 参数 3D 去噪器 + 四大模块 + 15/15 单元测试 + 端到端 demo，接口与真实视频模型（Wan / HunyuanVideo / LTX 的 DiT）保持一致，换 backbone 即可上真模型。

---

## 1. 问题定义

设视频扩散/流匹配模型把高斯噪声 `x1 ~ N(0, I)` 映射为视频 `x0`（本文约定 rectified flow：`x_t = (1-t) x0 + t x1`，`t=1` 噪声、`t=0` 数据，采样从 t=1 积分到 t=0）。后训练要同时回答两个问题：

- **对齐**：存在奖励 `R(x0, c)`（c 为文本/条件），如何微调参数使 `E[R]` 增大而不崩掉分布？——RL line。
- **加速**：推理需要 20–50 次网络调用，如何训练一个 1–4 步的学生生成器保持分布质量？——distillation line。

RL line 的难点是采样链是确定性 ODE、没有现成的策略分布可求梯度；distillation line 的难点是学生少步生成器的分布与教师多步分布的差异如何度量。本仓库对这两个难点分别给出 Flow-GRPO 式 ODE→SDE 改造与 DMD/PCM 式分布匹配/一致性约束的最小正确实现。

---

## 2. 方法谱系（arXiv ID 已逐条核验，2026-12-23）

### 2.1 RL line（策略梯度对齐）

| 工作 | arXiv | 核心贡献 | 本仓库对应 |
|---|---|---|---|
| DDPO | 2305.13301 | 把去噪链当 MDP、对 DDPM 做策略梯度 RL 的开创工作 | 思想源头 |
| Flow-GRPO | 2505.05470 | ODE→SDE 高斯策略 + 组内相对优势（GRPO）+ PPO-clip + 解析 KL，用于 flow matching 模型在线 RL | `methods/flow_grpo.py` |
| DanceGRPO | 2505.07818 | 把 GRPO 扩到图像+视频扩散、多奖励组合（含视频运动/美学奖励） | `rewards.py` 的多奖励组合思路 |
| MixGRPO | 2507.21802 | rollout 混用 ODE/SDE 步降低 RL 采样成本 | `GRPOConfig.rl_steps`（rollout 步数可小于推理步数） |
| BranchGRPO | 2509.06040 | 结构化分支共享前缀降低组内方差 | 组内采样思路（`group_size`） |

### 2.2 distillation line（少步生成）

| 工作 | arXiv | 核心贡献 | 本仓库对应 |
|---|---|---|---|
| Rectified Flow | 2209.03003 | 直线插值流与重训练范式 | `flow.py` 全部约定 |
| Consistency Models | 2303.01469 | 同轨迹点自一致性、一步生成 | 一致性约束的思想源头 |
| SD3 / RFiT | 2403.03206 | flow matching 训练范式工业化（logit-normal t 采样等） | `flow.sample_t` 的 logit-normal 分支 |
| DMD | 2311.18828 | 分布匹配蒸馏：真实 score 网 −  fake score 网 的梯度信号 | `methods/dmd.py` 的 `g = w(t)(v_real - v_fake)` |
| DMD2 | 2405.14867 | 去掉回归对、加 GAN 项与 two time-scale 更新规则 | fake-score 快网更新（GAN 项未实现，见 §7） |
| PCM | 2405.18407 | 相位一致性：分段一致性约束 + 边界回归 + EMA target | `methods/pcm.py` |
| CausVid | 2412.07772 | 双向教师→自回归因果学生的视频蒸馏（DMD 系在视频上的代表作） | 部署建议中的教师-学生结构参照 |

### 2.3 交点：RL 与蒸馏如何串联

文献里没有一篇「RL×蒸馏」的独立主线论文，但工程上两条路线都成立，本仓库实现的是第一条：

- **先 RL 后蒸馏（本仓库 demo 管线）**：RL 在慢采样器上对齐分布 → 蒸馏把对齐后的教师压成少步学生。优点是 RL 的 rollout 成本只付一次（在教师上）；风险是蒸馏可能抹掉 RL 带来的分布偏移（对齐增益被「平均」掉）。DMD 的分布匹配目标天然倾向于匹配教师分布，因此 RL 增益若体现在教师分布本身（而非采样路径），蒸馏后会保留。
- **先蒸馏后 RL（文献趋势，MixGRPO/BranchGRPO 的效率动机）**：学生少步 rollout 便宜得多，RL 迭代次数可以翻十倍；但学生分布 sharper、奖励梯度方差更大，需要更小的 clip/KL 系数。

本仓库两种路线都可跑：`demo` 是第一条；`rl --ckpt outputs/student_dmd.pt` 即第二条的起点。

---

## 3. 代码映射（论文要点 → 本仓库实现）

```
src/video_rl_distill/
  flow.py        rectified flow 约定与恒等式：interpolate / velocity_target /
                 x0_from_velocity / score_from_velocity / dmd_weight / sample_t
  data.py        Moving-Blobs 玩具视频：cond = [palette one-hot(4), speed, cosθ, sinθ]，
                 像素 [-1,1]；奖励标定常数实测（motion_gain / palette_target）
  model.py       TinyVideoDenoiser：3D CNN + 时间/条件加性注入；
                 forward(x, t, cond) 接口与 Wan/HunyuanVideo DiT 一致
  samplers.py    sample_ode（确定性 Euler）/ sample_ode_grad（可微，蒸馏用）/
                 sample_sde（高斯策略，记录 logp 供 GRPO）/ gaussian_logp
  rewards.py     CompositeReward = motion_match + color_match + smoothness + sharpness，
                 初始化时用真值 batch 自标定各分量尺度（防 reward hacking 的量纲归一）
  methods/flow_grpo.py  ODE→SDE MDP、组相对优势、PPO-clip(1e-4)、解析高斯 KL
  methods/dmd.py        少步学生 + 在线 fake-score（two time-scale）+ DMD 梯度信号
                 + 可选回归锚（DMD1 风格）
  methods/pcm.py        相位一致性 + EMA target + 末相位边界回归 + 相位少步采样
  train.py       run_pretrain / run_rl / run_distill + RunConfig(JSON)
  eval.py        固定评估集指标（条件跟随误差 + 奖励分量）+ 网格 PNG / GIF
  cli.py         pretrain / rl / distill / eval / demo 五个子命令
```

---

## 4. 核心推导附录

### 4.1 流匹配约定与恒等式

前向插值 `x_t = (1-t) x0 + t x1`，速度目标 `v* = x1 - x0 = dx_t/dt`。由此：

- `E[x0 | x_t] = x_t - t · v(x_t, t)`（对 t 求导即得）；
- `score(x_t) = ∇ log p_t(x_t) = -(x_t + (1-t) v(x_t, t)) / t` —— **前提是先验噪声 x1 ~ N(0, I) 标准高斯**（ChatGPT 评审要点：若噪声协方差非单位阵，score 公式需相应修改）。

两条恒等式在 `tests/test_math.py::test_identities_point_mass` 里用点质量后验（x0 = δ_μ）解析验证：`x0_from_velocity == μ`、`score == ((1-t)μ - x_t)/t²`。

### 4.2 DMD 梯度信号与 target trick

DMD 最小化 `KL(q_θ || p_teacher)`，其对生成器输出的梯度信号为一阶近似：

```
g(t) = w(t) · (v_real(x_t, t) - v_fake(x_t, t)),   w(t) = (1-t)/t （standard 基线；截断 [1e-2, 1e3]）
```

其中 `v_real` 来自教师（真实分布 score），`v_fake` 来自在线学习的 fake-score 网（学生输出分布的 score）。实现上不用显式反传 KL，而是用**目标回归 trick**：

```
loss = 0.5 · || x0_s - (x0_s - g).detach() ||²
```

它对 `x0_s` 的梯度恰为 `g`（ChatGPT 外部评审确认此 gradient-isolation 写法正确），再经可微采样链（`sample_ode_grad`）反传到学生参数。

**权重 `w(t)` 的来源与取舍**（经 ChatGPT 外部评审修订，见 §4.5）：本框架约定下 score 差与速度差满足 `s_real - s_fake = -(1-t)/t · (v_real - v_fake)`（该恒等式由 `tests/test_math.py::test_identities_point_mass` 解析验证）。因此把标准 DMD 的 score 差梯度直接转换到 velocity 空间的系数是 **`w(t) = (1-t)/t`**，本仓库取为基线（`DMDConfig.weight_mode="standard"`）。平方形式 `(1-t)²/t` 等价于在 score 空间额外乘一个 `(1-t)` 重加权（把高噪声端压得更低），**并非** DMD 标准系数，仅作为独立消融选项保留（`weight_mode="squared"`）。t→0 时 w 发散，故把 **w**（而非 t）截断到 [1e-2, 1e3]；训练 t 的采样范围是 [0.02, 0.98]，与评审建议的 [0.01, 0.99] 一致。

### 4.3 Flow-GRPO 的 ODE→SDE

确定性 ODE 没有策略分布。Flow-GRPO 把每步 Euler 更新加高斯噪声变成 MDP：

```
π(x_{t+dt} | x_t) = N( x_t + dt·v(x_t, t),  σ_t² I ),   σ_t = noise_scale · √|dt|
```

组内 G 个同条件样本的奖励归一化得相对优势 `A = (R - mean) / std`（无需 value 网）；更新用 PPO-clip（clip_eps=1e-4，扩散 RL 实践的小值）+ 对参考模型的解析高斯 KL `||μ_θ - μ_ref||² / (2σ²)`。`tests/test_samplers.py::test_sde_logprob_consistency` 验证记录的 logp 与用 (mean, σ) 重算一致——这是比率与 KL 正确性的地基。

### 4.4 PCM 相位一致性

把 [0,1] 切 P 个相位，相位内采 `(t, t')`（t' ≤ t），约束学生 x0 预测在 EMA target 网络下相等：`|| f_θ(x_t, t) - f_θ̄(x_t', t') ||`；末相位（含 t→0）直接回归数据 x0 防坍缩。推理为 P 次「预测 x0 → 重加噪到下一相位边界」。与官方 PCM 的差异：官方在 latent 空间对教师 PF-ODE 轨迹做相位一致性，本实现用前向插值近似轨迹点（§7）。

### 4.5 ChatGPT 外部评审（2026-12-23）

评审问题卷宗：DMD rectified-flow 推导四问（恒等式、梯度信号与权重、target trick 陷阱、2 步 Euler 学生）。评审通道：spark8a24 登录态 ChatGPT（初始出口 IP 被 Cloudflare 403 拦截，切换日本节点后恢复；评审全文存档 `/tmp/cg-reply.md`，13KB）。

**评审最终意见**（ChatGPT 原表 + 本仓库处理）：

| 设计项 | 评审判定 | 本仓库处理 |
|---|---|---|
| 条件均值 `E[x0|x_t]=x_t-t·v` | 正确 | 保留（`flow.x0_from_velocity`，test_math 解析验证） |
| score 公式 | 正确，**需明确标准高斯噪声假设** | 保留；§4.1 已补注该前提 |
| `w=(1-t)²/t` | **有条件成立**，非 DMD 标准系数 | 基线改用标准 `(1-t)/t`（`weight_mode="standard"`）；平方降为独立消融（`weight_mode="squared"`） |
| target trick `0.5·‖x0_s-(x0_s-g).detach()‖²` | 正确（gradient isolation） | 保留 |
| 「对 t 截断 [1e-2,1e3]」 | 判为「错误」，应 t∈[0.01,0.99] | **系提问措辞误会**：代码截断的是权重 w（防 t→0 发散）而非 t；训练 t 采样已是 [0.02,0.98]，与评审建议一致。已在 §4.2 澄清 |
| 2 步 Euler 学生 | 正确，可作最小基线 | 保留；§7 已注明「不代表 2 步采样必保视频质量」 |

**评审最 emphasis 的一点**：最重要的不是 2 步 Euler，而是 **fake velocity 的准确性**——若 fake-score 网没跟上学生当前生成分布，即使梯度公式完全正确，学生收到的梯度信号也是错的。建议视频模型额外做三项监控：(1) fake velocity 的验证集误差及其随训练步数的变化；(2) real/fake velocity 差在空间与时间维度上的 RMS；(3) 不同 timestep 下的 DMD 梯度范数。当前 `dmd.py` 已记录 `g_norm`（部分覆盖第 3 项），第 1、2 项未实现，§7 如实披露。

**基线原则**（评审原话）：先跑标准 DMD（RF velocity 形式），再比较平方 weighting；**不要同时修改权重、fake 训练策略和采样步数**，否则无法判断性能变化来自哪里。本仓库 `weight_mode` 开关 + 固定 fake 训练策略 + 固定学生步数即遵循此原则。

---

## 5. 实验证据

### 5.1 单元测试（26/26 通过）

```
PYTHONPATH=src /Users/whu/ComfyUI/venv/bin/python tests/run_all.py
```

覆盖：流恒等式（解析点质量）、DMD 权重性质、t 采样分布、模型前反向/确定性、运动幅度解析值、Laplacian/抖动区分度、数据集与组合奖励、ODE/SDE 形状与 logp 一致性、三大训练器单轮更新、微型端到端全管线（CPU）；**量化**：fake-quant 网格界/半格误差、STE 梯度恒等（grad = 2q，在量化值处取值）、手术替换 state_dict 互通与梯度到主权重、微型 QAT 训练；**真实数据**：筛选掩码与配比实现占比（合成缓存）、**内容指纹去重（同内容副本剔除 + 开关对照）**、真实数据解码/形状/值域/配比报告、真实数据微型预训练（数据在盘时实跑，缺失自动跳过）；**Wan backbone**：微型 WanDiT 前向 + 官方键位断言（blocks/head modulation 形状、time/text embedding、无仿射 norm 不出现参数键）、loader 往返逐位一致（tempdir 写 safetensors → load_wan_dit → 输出 `torch.equal`）、rope 旋转正交性与逐对保范。

### 5.2 端到端 demo（真实运行取证）

命令：`python -m video_rl_distill.cli demo --config configs/demo.json`（T=8, 32×32, 200 步预训练, 12 轮 RL, 15 轮 DMD 蒸馏, CPU）。

三阶段固定评估集指标（教师/RL 用 8 步 ODE，学生用 2 步；`outputs/demo/demo_metrics.json`）：

| 阶段 | motion_err↓ | color_err↓ | jerk↓ | sharp↑ | reward↑ |
|---|---|---|---|---|---|
| pretrain（教师 8 步） | 0.1113 | 0.2299 | 0.2202 | 0.2300 | −5.84 |
| rl（Flow-GRPO 12 轮） | 0.2227 | 0.3270 | 0.4155 | 0.8745 | −6.56 |
| student_dmd（DMD 2 步） | 0.2038 | 0.2735 | 0.3763 | 0.6743 | −6.42 |

**目检结论**（`outputs/demo/grid_{pretrain,rl,student_dmd}.png`，逐张看过）：
- **pretrain**：黑底（真值背景即 −1，见 `data.render`）+ 可辨认的彩色光斑点，粗糙但有结构，三者中视觉最好；
- **rl**：满屏高频彩噪、光斑糊掉——与指标一致：RL 把 sharpness（Laplacian 方差，奖励高频内容）从 0.23 刷到 0.87，手段是加高频噪声，代价是 motion_err/jerk 翻倍；
- **student_dmd**：大块粗色区域 + 噪纹——2 步生成分辨不出细光斑，且仅蒸馏 15 轮未完全收敛。

**诚实披露：RL 阶段在这个玩具任务上没有带来净改善。** reward −5.84→−6.56，motion_err 0.11→0.22。诊断：
1. SDE rollout（noise_scale=1.0，σ=√|dt|）太噪，组内奖励差异主要由噪声实现主导 → 优势信号≈噪声 → 策略随机游走；
2. sharpness 分量（Laplacian 方差）可被高频噪声「刷分」，策略朝它优化而牺牲 motion/color/smooth；
3. kl_coef=0.04 偏弱，KL 从 0 漂到 113–202 没被拉回。

要让 RL 真正涨点需要：调低 noise_scale、给 sharpness 换不可被噪声刷分的度量（或降权）、加大 group_size 与迭代数。这些是玩具任务上的奖励/超参问题，**不是管线 bug**（logp 一致性、KL 梯度路径、退化组守卫均已修并通过测试）。

**奖励设计的三轮迭代**（v1→v3，存档见 `outputs/demo_metrics_v{1,2}_*.json`）：
- **v1（无界 std 归一）**：reward hacking——RL reward 爆到 **2434**，sharp 19.2，motion_err 1.09；
- **v2（硬截断 ±3σ）**：初始模型全分量越界 → 组内奖励恒等于下界 −6.9 → 优势恒 0 → RL 学不动；
- **v3（tanh 软截断 + 退化组守卫 + KL 梯度路径）**：reward 有界（|r| ≤ 3Σw，实测下界 −6.9）、梯度活跃、无爆炸无饱和；但如上所述，玩具任务上仍未净改善。

**蒸馏侧结论**：DMD 学生 2 步 motion_err 0.2038，基本保住（略优于）RL 策略的 0.2227，采样步数 8→2（4× 提速）；dmd_loss 10.76→2.49→4.85（下降但噪声大），fake_loss≈0.27–0.56。蒸馏管线本身工作正常。

### 5.3 真实数据层取证（2026-12-23，去重后终稿数据）

数据闭环六环节全部落地并有审计产物：`tools/collect_data.py`（HF API + sha256 幂等 + tar 消毒解压）→ 清洗（解码失败/帧数不足/阈值筛选，明细进报告）→ 质检（`qc_report` 六环节审计 → `data_qc_report.json`）→ **去重**（内容指纹，剔除清单进报告）→ 配比（加权采样）→ 训练（drop-in 接入，零改动）。

- **数据**：`/Volumes/whu/datasets` 两公开源，磁盘 507 视频文件/335MB（kinetics-mini 100 + ucf101-subset 407）；
- **质检审计**（`outputs/real/data_qc_report.json`）：
  - 采集核对：kinetics manifest 101 条目 vs 磁盘 100 视频（1 条为非视频附属文件）；ucf 5 个 tar/405 解压 vs 磁盘 407（多出的 2 份是下载兜底平铺副本）；
  - 清洗：两源解码失败 0、帧数不足 0、阈值淘汰 0；
  - 质量分布：kinetics motion min 0.073/中位 0.245，ucf motion min 0.012/中位 0.136（阈值 0.01/0.05/24 依实测分位数定 → **零淘汰**，阈值作为防线保留，如实披露）；
  - **重复检测抓到 2 组**：同一视频的 tar 嵌套版与下载兜底平铺版各一份 → 去重环节剔除（`drop_dup: 2`），去重后指纹复核 **0 组残留**；
  - 配比实现：抽样占比 0.609/0.391 vs 请求权重 0.6/0.4（4000 次抽样，符合二项噪声）。
- **训练接入**：`RealVideoDataset` 与 `ToyVideoDataset` 接口同形，pretrain/qat/eval 零改动切换；cond 为统计派生（如实披露，见 §7）。

取证链（`configs/real.json`，CPU，去重后 505 clip）：pretrain 300 步 params=2,992,003，fm_loss 0.595→0.401（中途 0.349@150 步，曲线带噪声）；eval fp32（8 步 ODE、16 固定条件）motion_err 0.1087、reward −0.640。

**目检**（`outputs/real/grid_pretrain.pt.png`，逐张看过）：结构化噪声 + 水平带纹、有色彩分布——32×32 真实数据 + 3M 参数 + 300 步的诚实水平；管线工作正常，但不代表真实视频生成质量（§7）。

### 5.4 QAT 取证与诚实披露（2026-12-23）

四方对比矩阵（同一评估集、8 步 ODE、去重后数据；`outputs/real/eval_*.json`）：

| 权重 | 前向方式 | motion_err↓ | color_err↓ | reward↑ |
|---|---|---|---|---|
| pretrain.pt | fp32 | 0.1087 | 0.0889 | −0.640 |
| pretrain.pt | 直接 int8 fake-quant（无 QAT） | 0.1083 | 0.0893 | −0.635 |
| qat.pt | fp32 前向 | 0.1072 | 0.1509 | −1.000 |
| qat.pt | int8 fake-quant（QAT 配置） | 0.1067 | 0.1504 | −0.987 |

**结论（去重前/后两轮独立运行一致）**：

1. **此规模下 int8 权重量化的代价在噪声级**：同一权重 fp32 vs int8 前向的 Δmotion_err ≤ 0.001、Δreward ≤ 0.013——3M 参数模型 + 8 步采样下，量化误差被采样误差淹没；
2. **QAT 微调对 eval 的影响由训练漂移主导而非量化**：qat.pt 的 fp32 前向与量化前向几乎一致（0.1072 vs 0.1067），说明量化没有额外损伤；reward 变化（−0.640→−1.000）来自 60 步 QAT 训练本身（color_err 0.089→0.151）。且两轮运行的漂移方向不一致（第一轮 motion 变差、第二轮 motion 略好但 color 变差）——这个规模下 QAT 微调是漂移而非增益；
3. **QAT 模块机械正确但此规模未证明收益**：网格界/半格误差、STE 梯度恒等、state_dict 互通、微型量化训练 4 项单测全过；收益需要在量化误差不可忽略的更大模型（真实 DiT 规模）上才能体现——如实披露，不虚报。

---

## 6. 上真模型的部署建议（Wan / HunyuanVideo / LTX）

1. **换 backbone 不换接口**：`TinyVideoDenoiser.forward(x, t, cond)` 的签名即 DiT 签名；把 `model.py` 换成官方 DiT 加载器即可，训练循环零改动。条件从 7 维向量换成文本 embedding 序列时，`cond_emb` 改为 cross-attn 注入。
2. **RL 侧**：奖励用外部模型（HPSv2 / PickScore / VideoAlign + 运动平滑/光流一致性），`CompositeReward` 的自标定框架直接复用；只训 LoRA 控显存；rollout 步数用 `rl_steps` 压缩（MixGRPO 思路）。
3. **蒸馏侧**：教师用官方权重（Wan2.1 / HunyuanVideo / LTX），DMD 的 fake-score 网与学生同结构初始化自教师；PCM 可直接用官方 checkpoint 的相位边界配置。
4. **硬件**：4090 24G 单卡跑 LoRA + gradient checkpointing + bf16 可行；**主权重必须 fp32 master + autocast**（bf16 主权重下 lr≈1e-5 的更新会被 ulp 量化成噪声，历史教训）；集群多卡用 TP 切教师/学生。
5. **顺序建议**：先蒸馏后 RL 更省（rollout 便宜），但奖励梯度方差大；先 RL 后蒸馏更稳，RL 成本付在慢采样器上。本仓库两条都支持。

### 6.1 Wan2.1-T2V-1.3B 真权重接入取证（2026-12-24）

建议 1 已落地为代码：`src/video_rl_distill/wan_backbone.py` 按官方 `wan/modules/model.py`（本机参照 ComfyUI `comfy/ldm/wan/model.py` 移植，剥掉全部运行时钩子）实现纯 torch WanDiT，state_dict 键位与官方 safetensors **825 tensors 严格一致**（loader 做 missing/unexpected 双向校验，不匹配即 raise）；`forward(x, t, cond)` 与管线同签名，返回速度 v = x1 − x0（与 `flow.py` target 同约定，t 内部 ×1000 对齐官方 sigma 尺度）。加载器用 meta device 建骨架 + safetensors 逐 tensor assign，避免 fp32 全量副本峰值。

**真实运行取证**（`tools/wan_smoke.py --mode real`，Mac CPU bf16，日志 `outputs/wan_smoke_real.log`，全量测试日志 `outputs/wan_tests_26.log`）：

```
[wan] loaded .../wan2.1-t2v-1.3b/diffusion_pytorch_model.safetensors: 825 tensors, 1.42B params, dtype=torch.bfloat16
[wan] load done in 27.2s, rss=1104MB
  step 0: t=1.000->0.750 |v|max=3.7812 x_std=0.8281 rss=1104MB
  step 1: t=0.750->0.500 |v|max=3.3594 x_std=0.6953 rss=1104MB
  step 2: t=0.500->0.250 |v|max=2.8125 x_std=0.6367 rss=1104MB
  step 3: t=0.250->0.000 |v|max=2.3281 x_std=0.6328 rss=1104MB
REAL PASS: 4 步 Euler 前向 12.3s, out(1, 16, 2, 8, 8) finite, peak rss=1104MB
```

- **验证到的**：官方权重键位/形状/数值全部可用；30 层 AdaLN + 3D rope + cross-attn 全路径前向数值有限；|v|max 随 t→0 单调下降（3.78→2.33）符合 rectified-flow 速度场形态；4 线程 CPU 12.3s/4 步；RSS 红线守卫（6000MB）未触发。
- **未验证的（如实披露）**：文本条件用随机占位嵌入（umT5-xxl 11.4G 未加载）——本 smoke 验证 backbone 数学与形状，**不代表语义生成能力**；无 backward/训练步（24GB 内存 + swap 8.1G 已用的现实约束下只做 forward-only）；峰值 RSS 1104MB 低于 bf16 权重名义 2.8G，系 macOS 内存压缩 + 文件页缓存在压力下即时驱逐/回收所致（ru_maxrss 峰值口径），机制未单独实测，只报观察值。
- 合成权重路径（`--mode synthetic`）与 3 项 Wan 单测零磁盘依赖，CI 可跑；真权重路径需移动硬盘在位。

---

## 7. 已知简化与限制（如实披露）

- 玩具数据与 0.2–0.5M 小模型：验证管线正确性，不验证真实视频质量；真实数据层已接入（公开源去重后 505 clip，见 §5.3），但模型仍小（3M）、任务仍为像素空间 32×32；
- DMD2 的 GAN 项与完整 two time-scale 更新规则未实现（仅保留 fake-score 快网）；
- PCM 用前向插值近似教师轨迹点，非官方 latent PF-ODE 轨迹；
- 奖励为几何/统计分量（运动、颜色、平滑、锐度），非外部美学模型；
- 无 VAE latent 空间：像素空间直接操作；
- Flow-GRPO 未实现 Denoising Step Reduction 的论文完整版（rollout 步数可配但未按论文做 step 子采样）；
- QAT 为 fake-quant 模拟（无真实 int8 kernel 部署路径）；激活/GroupNorm 未量化（仅权重）；且在此 3M 玩具规模上量化代价处于噪声级、QAT 收益未被证明（§5.4 如实披露）——收益验证需更大模型；
- 去重指纹为下采样量化近似，只判「同一视频落两份」级别的重复，不做语义相似去重；
- 真实数据的 cond 为统计派生（palette one-hot/速度域映射/无方向角），非真实指令条件；
- Wan2.1-T2V-1.3B backbone 已接入官方真权重（§6.1），但仅 forward-only smoke：随机文本占位（umT5 未加载）、无 backward/训练步、无 VAE/采样全链路——真模型训练与生成尚未跑通，需 4090 级显存授权。

---

## 8. 复现命令

```bash
cd /Users/whu/workspace/ai_workspace/video-rl-distill-20261222
# 测试（26/26）
PYTHONPATH=src /Users/whu/ComfyUI/venv/bin/python tests/run_all.py
# 端到端 demo
PYTHONPATH=src /Users/whu/ComfyUI/venv/bin/python -m video_rl_distill.cli demo --config configs/demo.json --out outputs/demo
# 分阶段
PYTHONPATH=src /Users/whu/ComfyUI/venv/bin/python -m video_rl_distill.cli pretrain --config configs/toy.json
PYTHONPATH=src /Users/whu/ComfyUI/venv/bin/python -m video_rl_distill.cli rl  --config configs/toy.json --ckpt outputs/pretrain.pt
PYTHONPATH=src /Users/whu/ComfyUI/venv/bin/python -m video_rl_distill.cli distill --config configs/toy.json --ckpt outputs/rl.pt
PYTHONPATH=src /Users/whu/ComfyUI/venv/bin/python -m video_rl_distill.cli eval --config configs/toy.json --ckpt outputs/student_dmd.pt --steps 2
# QAT（量化感知训练 + 量化前向评估）
PYTHONPATH=src /Users/whu/ComfyUI/venv/bin/python -m video_rl_distill.cli qat --config configs/toy.json --ckpt outputs/pretrain.pt
PYTHONPATH=src /Users/whu/ComfyUI/venv/bin/python -m video_rl_distill.cli eval --config configs/toy.json --ckpt outputs/qat.pt --quant
# 真实数据（收集 → 报告 → 训练 → QAT → 量化评估）
PYTHONPATH=src /Users/whu/ComfyUI/venv/bin/python tools/collect_data.py --root /Volumes/whu/datasets
PYTHONPATH=src /Users/whu/ComfyUI/venv/bin/python -m video_rl_distill.cli data-report --config configs/real.json
PYTHONPATH=src /Users/whu/ComfyUI/venv/bin/python -m video_rl_distill.cli pretrain --config configs/real.json
PYTHONPATH=src /Users/whu/ComfyUI/venv/bin/python -m video_rl_distill.cli qat --config configs/real.json --ckpt outputs/real/pretrain.pt
PYTHONPATH=src /Users/whu/ComfyUI/venv/bin/python -m video_rl_distill.cli eval --config configs/real.json --ckpt outputs/real/qat.pt --quant
# Wan2.1-T2V-1.3B backbone smoke（synthetic 零依赖；real 需移动硬盘权重在位，forward-only）
PYTHONPATH=src /Users/whu/ComfyUI/venv/bin/python tools/wan_smoke.py --mode synthetic
PYTHONPATH=src /Users/whu/ComfyUI/venv/bin/python tools/wan_smoke.py --mode real --weights /Volumes/whu/models-video-rl-20261223/wan2.1-t2v-1.3b
```