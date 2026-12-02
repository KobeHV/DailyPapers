---
title: "PocketRL: Training a 7B Language Model with Reinforcement Learning on One RTX 5090"
method_name: PocketRL
authors: [Stephen Chung, Wenyu Du]
year: 2026
venue: arXiv
tags: [RLVR, post-training, memory-efficiency]
image_source: local
arxiv_html: https://arxiv.org/html/2611.37942v1
created: 2026-12-02
---

# PocketRL: Training a 7B Language Model with Reinforcement Learning on One RTX 5090

作者 / 机构：Stephen Chung、Wenyu Du，DualverseAI。  
发表时间 / 会议：2026 年 11 月 27 日，arXiv v1 预印本。  
论文 / 代码：[arXiv v1](https://arxiv.org/abs/2611.37942v1) · [官方代码](https://github.com/dualverse-ai/pocketrl)。

## 0. 速览

- **一句话总结**：PocketRL 将优化器状态投影到按激活拟合的子空间，再让训练与生成共享 BF16 权重，以降低 [[可验证奖励]] 强化学习的硬件门槛。
- **核心贡献**：① ActGRA 用层输入激活拟合投影方向，并周期性转换动量坐标。② 每个 BF16 权重配四位量化余量，累计容易被舍入吞掉的小更新。③ 同一份低精度权重用于生成和训练，省去独立副本。
- **主要结论**：Qwen2.5-Math-7B 在单张 RTX 5090 上运行正文基准的 100 步时峰值为 22.5 GiB。训练模型在六项数学评测中以温度 1 做 avg@8，均值为 43.0%，同一实现的 LoGRA 和 Dense 分别为 41.8% 和 40.1%。[表 2](https://arxiv.org/html/2611.37942v1#S3.T2) · [表 3](https://arxiv.org/html/2611.37942v1#S3.T3)。

## 1. 研究背景与问题定义

RLVR 每轮先按题目采样回答，再用程序判分并更新策略。传统实现的常驻开销包括优化器动量、全精度主权重和独立生成权重。数学 RLVR 的学习率较小时，直接更新 BF16 权重又可能反复落回同一个可表示值。论文的目标是让完整策略更新及在线采样共存于消费卡，并检验压缩后是否还能达到同等级数学性能。[原文 §1](https://arxiv.org/html/2611.37942v1#S1)。

## 2. 核心方法

ActGRA 在每层从输入激活拟合正交基 \(Q\)。设 \(g_t\) 为第 \(t\) 个 token 的输出梯度、\(x_t\) 为该 token 的层输入，压缩梯度可由投影后的激活直接计算：

$$
S=GQ=\sum_t g_t(Q^\top x_t)^\top.
$$

RowAdam 在压缩空间更新一阶动量，每行保留一个二阶标量。更新乘 \(Q^\top\) 后作用于完整权重。周期性重拟合时用 \(MQ_{\mathrm{old}}^\top Q_{\mathrm{new}}\) 重新表达动量。与 [[LoGRA]] 的随机基相比，这利用了训练数据的激活谱集中性。

每次写回 BF16 之前先加上上一步余量和当前更新，再将新的舍入误差按局部 BF16 间距做随机舍入，以四位保存。生成与训练读同一份 BF16 权重，余量参与下一次训练写回。

![图 3 · PocketRL 的压缩更新与共享权重](PocketRL-assets/2611.37942-fig3.svg)

*图 3。左侧沿激活拟合、压缩梯度、RowAdam 和投回全权重的路径阅读。右侧注意采样与训练共用蓝色 BF16 权重矩阵，训练写回另有舍入余量。原图未修改，作者 Stephen Chung、Wenyu Du，CC BY 4.0。来源：[原论文图 3](https://arxiv.org/html/2611.37942v1#S2.F3)。*

## 3. 实验设置与结果

- **显存与吞吐口径**：表 1 估算 7B 常驻预算由 113 降至 18 GiB，最大项变化来自优化器状态。表 2 固定每步 16 个 prompt、每个采样八个回答、每个回答最多 3,000 token。单张 5090 对 7B 的峰值为 22.5 GiB，100 步约 2.2 小时、估算 1.40 美元。27B 使用四张 5090，约 9.1 小时、23.59 美元。同表 Oat 的最便宜 7B 配置为 6.42 美元，27B 次低价 LoGRA 配置为 102.82 美元。
- **质量对比**：表 3 给出三个种子的 avg@8，在 MATH-500、两年 AIME、AMC、Minerva Math 和 Olympiad Bench 上取平均。7B ActGRA 为 43.0%，LoGRA 为 41.8%，Dense 为 40.1%。27B 的六项均值从基座的 47.87% 到 100 步后的 64.7%。$4.71 是论文所报告的 7B 整轮运行估价，和表 2 的百步估价对应不同训练量。[实验 §3](https://arxiv.org/html/2611.37942v1#S3)。
- **机制证据**：在文中给出的 7B 设置下，秩 128 激活拟合投影保留约 45% 的梯度平方范数，随机投影约为 7%。这个量描述投影保留的信号，性能仍以独立评测为准。[分析 §3.3](https://arxiv.org/html/2611.37942v1#S3.SS3)。

## 4. 局限与个人思考

作者将证据限定在 Qwen 家族和六项数学测试，租赁成本也依赖报价。表 1 的常驻预算适合定位节省来自哪里，卡能否跑下应优先看表 2 的实际峰值和具体 rollout 设置。ActGRA 对 Dense 的领先只在这套训练与评估条件下有证据，作者提出的低秩正则化解释仍是假设。若迁移到实用 [[Agentic RL]]，应检查长轨迹、工具切换和更高并发是否把峰值转移到 KV cache、激活或流水线缓存，并在等 token 预算下比较。本文最扎实的结论是单机可运行性。[表 1–3 及 §3.2](https://arxiv.org/html/2611.37942v1#S3)。

## 5. 复现与延伸阅读

官方包提供 1.5B、7B、27B 配方和自定义判分接口。仓库说明公开包的原生共享权重解码器与论文运行使用的生成栈存在差异，直接复跑时应报告实际版本、峰值和训练时间。此次核对论文与公开配方入口，未运行训练。对照 [[LoGRA]] 可将拟合基的贡献与共享权重带来的系统节约分开检查。[官方代码与配方](https://github.com/dualverse-ai/pocketrl) · [公开权重](https://huggingface.co/stephenchungmh/pocketrl)。

