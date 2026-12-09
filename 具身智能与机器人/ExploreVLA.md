---
title: "Never Stop Learning: Test-Time Reinforcement Learning for Vision-Language-Action Models"
method_name: ExploreVLA
authors: [Xinying Yi, Jingjing Jiang, Chao Ma]
year: 2026
venue: arXiv
tags: [VLA, test-time-RL, robot-learning]
image_source: online
arxiv_html: https://arxiv.org/html/2612.12304v1
created: 2026-12-09
---

# ExploreVLA

上海交通大学。2026 年 12 月 8 日提交 v1。[原论文](https://arxiv.org/html/2612.12304v1) · [项目页](https://swilder7.github.io/explore-vla/)。

## 0. 速览

- **一句话总结**：在测试时用可回滚仿真试跑不同动作块，用物理进度选择下一步，并更新 VLA。
- **核心贡献**：协调高置信与探索动作；对同初态的动作块给密集物理过程分；以适配不同动作架构的组相对更新把反馈写回策略。
- **主要结论**：UniVLA 在 SimplerEnv-WidowX 从 69.8% 到 81.3%，ACG 在 DexMG 的同流程对照中从 36.27% 到 46.19%。[正文 §4](https://arxiv.org/html/2612.12304v1#S4)。

## 1. 研究背景与问题定义

只依赖预训练 [[VLA]] 的高概率动作，采样容易得到一组近似轨迹，二值成功信号则难以告诉控制器哪一步有用。论文把语言指令、当前观测和可缓存的仿真状态作为输入，输出实际前进一步的动作块与更新后的策略。任务提供能测量进度的物理信号。

## 2. 核心方法

每步从当前策略取利用候选，并加入扩大分布的探索候选。各候选由同一仿真快照起跑，按对象对齐等任务相关物理信号累积分数。评估后恢复状态并执行分数最高的块。只有最高分相对候选均值的优势超过门槛时，才用组相对回报更新策略。论文分别处理自回归动作头与扩散类动作头，将 [[GRPO]] 的组相对思想用于两种策略的优化。[正文 §3](https://arxiv.org/html/2612.12304v1#S3)。

![ExploreVLA 原论文图 1](https://arxiv.org/html/2612.12304v1/figure_method.png)

*图 1。重点看候选动作如何从共享初态分支，过程分如何同时进入动作选择和策略更新。图源为论文原站。[原图](https://arxiv.org/html/2612.12304v1#S2.F1)。*

## 3. 实验设置与结果

- 测试使用 SimplerEnv-WidowX、DexMG 和 RoboCasa。主结果在三基准的平均成功率分别为 81.3%、46.19% 和 43.8%，对应的模型、任务与基线各异。
- 消融用重新评估的 UniVLA 和 ACG 作同流程基线。尝试其他扩大动作采样的方法也带来增益，协调探索与利用进一步提高成功率。
- 单纯按物理分从候选挑动作的 Best-of-N 也有增益，说明选择本身有贡献。作者同时报告正式流程更耗时。[正文 §4](https://arxiv.org/html/2612.12304v1#S4)。

## 4. 局限与个人思考

快照回滚、密集物理条件与多候选执行是实验的重要依赖。现有证据来自仿真。抓握不稳与双臂对象未稳定的失败说明，任务进度奖励可能无法覆盖动作块内部稳定性。后续比较宜固定候选数和模拟步数，区分多试一次带来的收益与参数更新的收益。

## 5. 复现与延伸阅读

复核宜以同一策略和初态对照直接执行、等预算 Best-of-N 与完整在线更新，分开记录成功率、仿真步数和墙钟。此次核对论文与项目入口，未运行训练。[[ReCal-VLA]] 可作为不同数据来源下如何对待模型反馈的对照。[项目页](https://swilder7.github.io/explore-vla/)。
