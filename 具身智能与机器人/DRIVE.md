---
title: "Many Ways to Succeed: Diversity-Driven RL Fine-Tuning for VLA Generalization"
method_name: DRIVE
authors: [Haoru Li, Jinmei Liu, Zhiyong Wang, Xiaoming Li, Zhenhong Sun, Daoyi Dong, Chunlin Chen, Zhi Wang]
year: 2026
venue: arXiv
tags: [VLA, PPO, robot-learning, generalization]
image_source: local
arxiv_html: https://arxiv.org/html/2610.09943v2
created: 2026-12-02
---

# Many Ways to Succeed: Diversity-Driven RL Fine-Tuning for VLA Generalization

作者 / 机构为 Haoru Li、Jinmei Liu、Zhiyong Wang、Xiaoming Li、Zhenhong Sun、Daoyi Dong、Chunlin Chen、Zhi Wang，南京大学、香港中文大学、澳大利亚国立大学、悉尼科技大学。阅读版本为 2026 年 11 月 27 日的 arXiv v2。[论文](https://arxiv.org/html/2610.09943v2)。

## 0. 速览

- **一句话总结**：机器人任务成功之后还可以区分做法，DRIVE 把同条件下较少见的成功策略转成 VLA 强化微调的奖励。
- **核心贡献**：分开测量全部轨迹和成功子集的多样性；用软时间对齐减少执行速率差异的干扰；只对成功轨迹赋予多样性奖励并做势函数塑形。
- **主要结论**：与普通 RL 微调相比，三个模拟基准的 OOD 宏平均在 π₀ 上从 48.1% 到 53.4%，在 π₀.₅ 上从 71.1% 到 73.1%。双臂实机两任务、三类扰动的平均成功率从 64% 到 75%。[正文 §5](https://arxiv.org/html/2610.09943v2#S5)。

## 1. 研究背景与问题定义

同一抓取或按压任务可能有多条有效路径。仅看成功率会漏掉策略保留了多少可行行为。正文用 ManiSkill3 的匹配初态比较 SFT 与 RL 微调，发现全部轨迹的相似度上升，但成功子集的相似度下降。Pass@K 描述预算内是否出现成功，Coverage@K 描述成功轨迹对指定参考集合的覆盖。参考集合来自每配置 256 次 SFT 采样，两者衡量的问题不同。[原文 §3、图 2](https://arxiv.org/html/2610.09943v2#S3.F2)。

## 2. 核心方法

[[VLA]] 读语言、视觉和本体观测，输出动作块。DRIVE 在同任务、同环境条件下采集一组 rollout，保留各决策时刻的 VLM 表征形成特征轨迹。用 [[全局对齐核]] 对两条特征序列做单调软对齐，同一动作以不同速度执行时仍能匹配。组内两两相似度转成相对新颖度，失败轨迹不拿多样性奖金，成功轨迹的奖励再与环境奖结合做势函数塑形，用 [[PPO]] 更新策略。[正文 §4](https://arxiv.org/html/2610.09943v2#S4)。

![DRIVE 原论文图 3](DRIVE-assets/2610.09943-fig3.png)

*图 3。左侧是每个决策步的特征表示，中间允许局部时间错位，右侧将两两相似度转为成功条件下的多样性奖励。注意红叉失败轨迹的奖励项被遮罩。原图未修改，CC BY 4.0。[原图](https://arxiv.org/html/2610.09943v2#S3.F3)。*

## 3. 实验设置与结果

- **模拟**：LIBERO-Plus、ManiSkill3、RoboTwin 2.0，以常规强化微调为基线。两个骨干分别在 12 个基准切片中的 11 个提高，OOD 宏平均增加 5.3 和 2.0 个百分点。
- **实机**：双臂 AgileX PiPER-X 分别做按铃与按订书机。干净、干扰物、桌面背景和光照四种条件，每个任务与条件组合评估 50 次。按铃的 OOD 均值从 64.0% 到 72.7%，按订书机从 64.0% 到 77.3%，合计 75.0%。训练使用与实机配置对齐的模拟环境，两种方法共用 SFT 初始化。[表 1、表 2](https://arxiv.org/html/2610.09943v2#S5)。

## 4. 局限与个人思考

成功才给多样性奖励，避免模型靠古怪的失败轨迹获益。它也意味着成功极少时，能用于比较的样本数会小，可能先需要改进初始策略。配对计算随组大小增长，GAK 能否识别真正不同的解法还取决于表征是否区分接触与无关视觉变化。实机结果支持对有限扰动下泛化的判断，长程任务与新机器人形态仍需独立验证。[原文 §6](https://arxiv.org/html/2610.09943v2#S6)。

## 5. 复现与延伸阅读

首个可做的验证是控制初态、每组 rollout 数和相同训练预算，对比常规 PPO 与 DRIVE，分别记录成功率、成功子集轨迹相似度和实机扰动结果。此次核对论文方法和实验，未运行训练。[[pi0.5]] 提供骨干背景，[[ReCal-VLA]] 可对照另一种使用环境轨迹的思路，前者在成功解法间分配奖励，后者依据配对优势控制模型轨迹的权重。[论文](https://arxiv.org/abs/2610.09943v2)。
