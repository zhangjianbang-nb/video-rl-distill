"""video_rl_distill：视频扩散模型的强化学习（Flow-GRPO）与步数蒸馏（DMD/PCM）框架。

在玩具视频数据上完整可跑（CPU/MPS），方法学对应：
  - Flow-GRPO  (arXiv:2505.05470)  在线策略梯度 RL 微调 flow matching 模型
  - DMD/DMD2   (arXiv:2311.18828 / 2405.14867)  分布匹配蒸馏（教师→少步学生）
  - PCM        (arXiv:2405.18407)  相位一致性蒸馏（本框架为 flow 适配简化版）
"""

__version__ = "0.1.0"
