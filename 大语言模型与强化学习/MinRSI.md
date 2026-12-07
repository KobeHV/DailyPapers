---
title: "Minimalist Recursive Self-Improvement: Autonomous Strategy Evolution and Its Stability Limits"
method_name: MinRSI
authors: [Yuxiang Lu, Dongjie Wang, Yanjie Fu, Yanyong Huang, Dong Han, Wei Fan]
year: 2026
venue: arXiv
tags: [RSI, RLVR, reasoning]
image_source: online
arxiv_html: https://arxiv.org/html/2612.07676v1
created: 2026-12-07
---

# MinRSI

东北师范大学、澳门大学、西南财经大学、奥克兰大学。2026 年 12 月 4 日提交 v1。[原论文](https://arxiv.org/html/2612.07676v1) · [代码](https://github.com/TheKingOfFPS/MinRSI)。

## 0. 速览

- **一句话总结**：用二值数学答案判分驱动多代自动训练，观察模型如何改变推理策略以及何时出现退化。
- **核心贡献**：对照监督式 ScafRSI 与仅结果的 MinRSI；从相同训练状态分支以比较纯文本和在线工具；用工具行为、准确率及熵的逐代轨迹检查稳定性。
- **主要结论**：在报告的原生加速器小时口径，MinRSI 约用十分之一时间达到 ScafRSI 终点均值。在线分支一个种子从 R16 到 R17 的工具调用升至 94.95%，开工具准确率从 73.03% 到 67.67%。[原文 §3、§5](https://arxiv.org/html/2612.07676v1#S5)。

## 1. 研究背景与问题定义

二值可验数学题使训练者能把策略变化和最终答案分开分析。作者在同一个 Qwen2.5-Math-1.5B 基座及固定数学语料上，询问多代进步是否需要外部示范、复杂课程或更长推理。输入是训练问题、答案和当前模型，输出是下一代适配器。研究对象是受控数学环境下的 [[递归自我改进]]。

## 2. 核心方法

ScafRSI 在带外部训练设计的监督式自训练流程中迭代。MinRSI 从基座直接采当前策略样本，对最终答案做二值判分，并以 Dr. GRPO 更新秩 32 的 LoRA。分支实验从相同 R5 检查点及优化器状态起步，一路保持纯文本交互，另一路在训练中执行 Python。推理时再次分开工具打开与关闭的条件，公用 3,000 token 预算。

![MinRSI 原论文图 1](https://arxiv.org/html/2612.07676v1/fig1-overview.svg)

*图 1。A 比较两种多代训练设计，B 在共同 R5 状态处拆分文本和工具训练，C 说明课程、奖励与统一推理预算的对照。[原图](https://arxiv.org/html/2612.07676v1#S1.F1)。*

## 3. 实验设置与结果

- 纯文本路线三种子持续到第 15 代，论文报告每条 lineage 用时低于 30 A100 小时，并在固定推理预算下比较多项外部数学评测。原生加速器时是正文的资源口径，不能外推成任意硬件下的倍数。
- 文本路线后期生成 Python 的频率下降，确认正确率仍提高。在线工具路线能提高开工具成绩，但纯文本能力需独立检查。
- 在线路线只有一个种子延至 R17。统一审计的 5,292 题上，R16 到 R17 的开工具准确率 73.03% 降到 67.67%，关工具从 64.61% 降到 58.86%，同期调用率从 89.19% 到 94.95%。[原文图 7](https://arxiv.org/html/2612.07676v1#S5.F7)。

## 4. 局限与个人思考

这是单基座、固定数学语料和明确答案判分下的证据。工具使用是行为量，正确率才是结果量。R17 的单种子下降无法证明更长训练普遍崩溃，也不足以将调用增加判定为唯一成因。要追踪策略退化，可先固定题目、预算和工具状态进行逐题回归，再增加独立种子验证出现频率。

## 5. 复现与延伸阅读

公开提供代码与模型。本次仅核对协议和入口。复核应优先验证 R5 两分支的权重、优化器与随机状态，并一起记录正确率、调用频率、预算终止、执行错误及非数学留出集。与 [[RACE]] 对照可看到另一条递归改进路径，即只修改规则池并保留基础模型。[代码](https://github.com/TheKingOfFPS/MinRSI) · [模型](https://huggingface.co/YuxiangLu/MinRSI-1.5B)。
