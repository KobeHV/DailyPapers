---
title: "ReCal-VLA: Sample-Efficient VLA Reinforcement Learning via Replay-Calibrated World-Model Mixing"
method_name: ReCal-VLA
authors: [Xiaowen Chang, Haoming Xu, Yiqi Deng, Yaqing Xu, Xiurui Guo, Wenchao Xue, Jiafeng Xu, Hao Dong]
year: 2026
venue: arXiv
tags: [VLA, GRPO, world-model, robot-learning]
image_source: local
arxiv_html: https://arxiv.org/html/2611.41252v1
created: 2026-12-02
---

# ReCal-VLA: Sample-Efficient VLA Reinforcement Learning via Replay-Calibrated World-Model Mixing

作者 / 机构为 Xiaowen Chang、Haoming Xu、Yiqi Deng、Yaqing Xu、Xiurui Guo、Wenchao Xue、Jiafeng Xu、Hao Dong，中国科学院大学、QYRO、北京航空航天大学、中国人民大学、北京理工大学、北京大学。2026 年 11 月 30 日提交 arXiv v1。[论文](https://arxiv.org/html/2611.41252v1) · [项目页](https://zhachang2.github.io/ReCal-VLA-page/)。

## 0. 速览

- **一句话总结**：用实测动作的配对回放，分别估计世界模型轨迹该信多少，以及下一阶段还该收集多少环境轨迹。
- **核心贡献**：按来源分别归一化 [[GRPO]] 优势；双向回归分别控制模型轨迹梯度与环境采样量；把有限的环境交互分配给仍有成败混合结果的任务。
- **主要结论**：LIBERO 四套件平均 68.8%，纯世界模型基线为 61.2%。对每步 128 条轨迹的纯模拟器基线，成功率接近并节省 43.4% 模拟轨迹。双臂叠衣实机达到 84%，固定混合也是 84%，训练机器人回合从 80 减到 44。[表 1–2](https://arxiv.org/html/2611.41252v1#S4.T2) · [表 5](https://arxiv.org/html/2611.41252v1#S4.T5)。

## 1. 研究背景与问题定义

给定初始画面和语言指令，已有监督微调的 [[VLA]] 分块生成机器人动作。轨迹可以来自目标环境，也可以由动作条件视频模型和视觉成功分类器给出。策略若主要在后者中训练，可能提高模型的判定成功率，而实测没有相应改善。组内共同偏置会被 GRPO 的中心化抵消，更关键的误差是把组内成功与失败顺序颠倒，或把实际有差异的组判成全成全败。[原文 §1、§3.1](https://arxiv.org/html/2611.41252v1#S3.SS1)。

## 2. 核心方法

每个初始状态采样环境组或模型组，按来源分别计算组相对优势。用 $w$ 缩放模型优势后更新共享 VLA 策略，样本占比和每条样本的梯度权重独立控制。每个阶段结束后从已经采集的环境轨迹留出动作序列，以同一初始帧和动作在世界模型中重放。设配对的环境优势和模型优势分别为 $b$、$a$，两个无截距最小二乘斜率为：

$$
\lambda=\frac{\sum ab}{\sum a^2},\qquad
\kappa=\frac{\sum ab}{\sum b^2}.
$$

用 $w=\max(\lambda,0)$ 缩放模型优势。用 $1-\kappa$ 经限幅设置下一阶段环境份额。模型凭空造出变异时主要抬高 $\sum a^2$，压低 $\lambda$；模型漏掉实际成败差异时 $\kappa$ 下降，从而提高环境采样。论文再按各任务的混合结果比例分配环境组，初始状态仍按任务均匀抽样。[原文 §3.2–3.4](https://arxiv.org/html/2611.41252v1#S3.SS2)。

![ReCal-VLA 原论文图 2](ReCal-VLA-assets/2611.41252-fig2.png)

*图 2。上半部蓝绿两路分别做组内归一化，橙色系数调节模型优势。下半部以环境动作回放得到两个斜率，再更新权重、环境占比和任务分配。原图未修改，CC BY 4.0。[原图](https://arxiv.org/html/2611.41252v1#S3.F2)。*

## 3. 实验设置与结果

| 设置 | ReCal-VLA | 对照与条件 |
|---|---|---|
| LIBERO 四套件，300 步 | 68.8%，21.8k 模拟器样本 | WM-Only 61.2%；Sim-Only 每步 128 条，67.7% / 38.4k；每步 256 条，77.2% / 76.8k |
| LIBERO-PRO 四套件 | 81.9% | MERL 79.7%，对照数来自其报告 |
| 双臂叠衣，10 轮训练 | 84%，44 个实机训练回合 | Fixed Hybrid 84% / 80；Real-Only 86% / 160；每种设定单次训练，最终评测 50 回合 |

LIBERO 各方案使用相同的一条示范 OpenVLA-OFT 初始化。四套件结果分开报告，Long 仍只有 28.2%。Spatial 消融中，从动态环境配比到加入模型优势权重、再到任务分配，成功率依次为 80.6%、81.4%、85.0%。这个消融说明分配在该套件的贡献大，跨任务收益要分别检查。[正文表 1–5](https://arxiv.org/html/2611.41252v1#S4)。

## 4. 局限与个人思考

最有说服力的是实机回合和固定混合基线都直接对照，且真实奖励与模型奖励误差有明确定义。实机只有双臂叠衣单任务，并使用该任务的示范进一步微调世界模型，每种设定也只有一次训练。84% 与 86% 的两点差距不能据此解释成统计等效。模拟轨迹节省也不是同样幅度的总算力节省，模型刷新、生成和校准都有成本。优先复核在新任务、不同基座和更长动作块上，两个斜率能否持续预测真实收益。[正文 §4.1、§4.6](https://arxiv.org/html/2611.41252v1#S4.SS6)。

## 5. 复现与延伸阅读

模拟部分从 OpenVLA-OFT、RLinf 发布的套件专用 Wan2.2-TI2V-5B 动作条件模型和视觉成功分类器起步。复现时分别记录环境轨迹、模型轨迹、校准频率、训练时长和各套件成功率。已核对论文和项目入口，未运行训练。MERL 可用来对照在固定真实预算下调模型权重的思路，[[世界动作模型]] 可帮助区分本文的外置视频模型与联合预测动作的架构。[项目页](https://zhachang2.github.io/ReCal-VLA-page/) · [MERL](https://arxiv.org/abs/2610.16517)。
