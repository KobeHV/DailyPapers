---
title: "DexScale: A Disaggregated, Live-Editable Framework for Continual Robot Learning at Scale"
method_name: DexScale
authors: [Sam Mady, Mohak Bhardwaj, Asif Rana, Nicholas Blauch, Jessica Yin, Jayjun Lee, Patrick Yin, Karl Van Wyk, Ankur Handa, Nathan Ratliff]
year: 2026
venue: arXiv
tags: [robot-learning, PPO, continual-learning]
image_source: online
arxiv_html: https://arxiv.org/html/2612.04162v1
created: 2026-12-04
---

# DexScale

作者来自 NVIDIA。2026-12-02 提交 arXiv v1。已静态核对论文和项目入口。[原文](https://arxiv.org/html/2612.04162v1) · [项目页](https://dex-scale-framework.github.io/)。

## 0. 速览

- **一句话总结**：让机器人强化学习任务保持运行，研究员或智能体可在不中断整个任务的情况下调整奖励、课程、数据与计算资源。
- **核心贡献**：独立调度采样与学习；用共享 GPU 缓冲区传输经验；为运行时更改声明需保留和重置的状态。
- **主要结论**：Kuka–Allegro 四卡训练到达 ADR 50 的平均时间为 2.47 小时，同步基线为 7.33 小时。集群奖励更改到首次记录更新的时间从 423 秒降到 28 秒。[原文 §V](https://arxiv.org/html/2612.04162v1#S5)。

## 1. 研究背景与问题定义

一体化脚本中，同一 GPU 往往轮流生成经验与更新策略。任务、奖励或仿真配置调整可能触发重建场景和重启任务。DexScale 面向需要反复诊断的机器人控制训练，接受来自不同任务与仿真配置的轨迹，产出持续更新的策略与可恢复状态。

## 2. 核心方法

生成器推进并行仿真并写入共享经验缓冲，学习器取 batch 做 [[PPO]] 或其他策略更新，再回传新策略。统一的张量接口约束状态、动作、奖励与算法所需字段。控制面用独立的变更边界处理局部修改。更新奖励可保留已有仿真进程，扩容可调整采样器，而策略和经验是否保留由更改类型决定。

![DexScale 原论文图 4](https://arxiv.org/html/2612.04162v1/runtime-simple.png)

*图 4。控制面管理进程与资源，各节点沿生成器、GPU 缓冲区、学习器和策略回传形成训练回路。图为作者原站链接。[正文 §III](https://arxiv.org/html/2612.04162v1#S3)。*

## 3. 实验设置与结果

- Kuka–Allegro 四张 L40S，解耦配方 3 张卡采样、1 张卡学习，分别用 2.47 小时和 9.9 GPU·小时到 ADR 50，同步为 7.33 小时和 29.3 GPU·小时。解耦 6 次，同步 4 次。并行环境数与每次更新的 PPO epoch 不同。
- 奖励修改从提交到首次训练更新，单机从 160 秒降至 24 秒，集群从 423 秒降至 28 秒。集群计时不含节点排队。
- 五技能持续训练运行 77.9 小时，8 张 GPU 起步，增到 16 张。智能体与研究员的九日活动报告超过 1,000 次启动、八项人形任务，后者为策略开发过程的记录。[正文 §V](https://arxiv.org/html/2612.04162v1#S5)。

## 4. 局限与个人思考

奖励迭代时间最能直接说明系统优势。2.97 倍属于两套完整训练配方的比较，应追加环境数量、PPO 更新数与数据量对齐的消融。论文把接入实机数据作为后续方向，五项技能在 77.9 小时内加入也无法证明长期无遗忘。连续重训应记录每次版本改变后的旧技能回归、数据年龄和行为策略版本。

## 5. 复现与延伸阅读

先复核奖励热改的端到端计时，再在相同 GPU、训练目标和尽量一致的采样与更新配置下比较同步与解耦。本文未运行训练。与 [[ReCal-VLA]] 对照可区分如何配置不同数据源与如何估计模型来源的训练价值。[项目页](https://dex-scale-framework.github.io/)。
