---
title: "AgentCR: Self-Improving Agentic Recommendation by Evolving Decision Competence"
method_name: AgentCR
authors: [Wei Yang, Zihan Lin, Yiqun Chen, Xiao Zhang, Rui Zhong, Jiaxin Mao, Cheng Chen, Huan Ren]
year: 2026
venue: arXiv
tags: [RSI, agents, recommendation]
image_source: online
arxiv_html: https://arxiv.org/html/2612.11277v1
created: 2026-12-09
---

# AgentCR

小红书、中国人民大学。2026 年 12 月 7 日提交 v1。[原论文](https://arxiv.org/html/2612.11277v1) · [代码](https://github.com/llm-ml/AgentCR)。

## 0. 速览

- **一句话总结**：让推荐智能体从成败反馈中学会何时改动原排序，并将经验分别存入偏好记忆和模型参数。
- **核心贡献**：生成可追溯的协作重排经验；用反思更新可复用偏好；用结果训练保留原先正确判断的决策策略。
- **主要结论**：工业召回命中用户的同候选重排，提示版和训练版 R@1 分别为 25.38% 和 32.89%，SASRec 原排序为 29.39%。[表 1](https://arxiv.org/html/2612.11277v1#S5)。

## 1. 研究背景与问题定义

能说出用户偏好并不意味着能从候选中挑出正确条目。输入是用户历史、召回候选与基础顺序，输出是重排结果。作者用改正原榜首和改坏原正确榜首拆解净收益，使 [[递归自我改进]] 的迭代可用成败数据审查。

## 2. 核心方法

协作代理根据历史与候选形成推荐决策，保留反馈和产生决策时用到的证据。反思路径把经验提炼为可检索偏好知识。参数路径把行为结果转成保留先验的监督样本，更新排序策略，避免模型见到一个可讲通的解释就改变原排序。新策略回到后续协作中，推动决策和经验持续更新。[正文 §4](https://arxiv.org/html/2612.11277v1#S4)。

![AgentCR 原论文图 1](https://arxiv.org/html/2612.11277v1/figures/agentcr_main1.jpg)

*图 1。阅读时沿经验生成、反思保留与参数内化两路反馈回到协作决策，区分记忆变化与策略变化。[原图](https://arxiv.org/html/2612.11277v1#S3.F1)。*

## 3. 实验设置与结果

真实召回列表评测使用相同 SASRec 前十候选，统计召回到正例的用户。CDs & Vinyl 的提示版与训练版 R@1 为 22.56% 和 28.52%；工业数据为 25.38% 和 32.89%。CDs & Vinyl 上，改正次数由 88 降到 39，但改坏次数由 120 降到 10，净改进从 −32 变为 +29。CF-hard 使用额外构造的挑战候选，适合检验判别，不能作为线上收益估算。[正文 §5](https://arxiv.org/html/2612.11277v1#S5)。

## 4. 局限与个人思考

最有启发的证据是收益来自少做有害改动，而不是改动更多。当前重排结果以正例已进入候选为条件，对召回遗漏、真实反馈偏差和线上适应性并未给出同等证据。可把保守干预与简单置信阈值基线对照，再用跨时间留出集检查是否只记住已有用户行为。

## 5. 复现与延伸阅读

先固定召回列表与评估人群，报告提示版、仅记忆版和训练版的 R@1、改正、改坏与保留数量。此次核对论文和代码入口，未运行评估。[[RACE]] 提供另一种迭代对照，直接变更规则池，并用确定性复跑决定保留。[代码](https://github.com/llm-ml/AgentCR)。
