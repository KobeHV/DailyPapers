---
title: "Harness^2: Recursive Agent Harnessing for an Open World"
method_name: Harness2
year: 2026
venue: arXiv
tags: [daily-papers, agent]
image_source: local
arxiv_html: https://arxiv.org/html/2610.14224
created: 2026-12-21
---

# Harness^2: Recursive Agent Harnessing for an Open World

作者 / 机构：Ruiyao Xu, Yanfei Chen, Zhongying CuiZhu, Bhavana Dalvi Mishra, Yifei Ming, Han Yu, Rujun Han, Chen-Yu Lee, Tomas Pfister，Google Cloud AI Research、Northwestern University 等。  
发表时间 / 会议：arXiv 预印本，记录日期 2026-10-09。  
论文 / 代码链接：[论文](https://arxiv.org/abs/2610.14224) · [HTML](https://arxiv.org/html/2610.14224)

## 0. 速览

- **一句话总结**：Harness2 用任务内探测与跨任务经验更新两层[[递归自我改进|递归]]改善代理[[智能体执行框架|执行框架]]。
- **核心贡献**：提出对候选修改进行对照探测并组合的流程，适用于缺少即时真值验证的任务。把修改经验整理为后续任务可用的改进框架。
- **主要结论**：一次改进在 WorkBuddy-Bench、JobBench、LAB 的四种模型框架配置上均有收益，最高分别为 11.5 分、4.5 分和 11.8 个百分点。图 7 说明经验库质量影响后续收益。

## 1. 研究背景与问题定义

代理运行效果依赖提示、记忆、工具和编排组成的执行框架。开放任务往往缺少在线真值，单次任务优化也未必改善下一次任务。

## 2. 核心方法

图 3 展示任务层与改进层。任务层提出通用和领域修改，执行探测比较并组合候选。改进层总结修改经验形成可复用的改进框架，供后续任务使用。并行与顺序递归增加任务内探索预算。

![图 3](assets/Harness2-fig3.png)

*图 3。任务内探测组合与跨任务经验更新之间的关系。 来源：[论文原文](https://arxiv.org/html/2610.14224)。*

## 3. 实验设置与结果

作者比较 WorkBuddy-Bench、JobBench 和 LAB 上的基础框架与其他改进方法。图 6 将执行和改进词元一起计入预算。图 7 显示未利用探测和经验库的直接修改可能降低表现。

## 4. 局限与个人思考

把任务表现与后续改进能力分开衡量是关键。图 7 的部分跨任务结果采用回顾性经验，不能直接代表严格在线学习。探测比较仍依赖模型判断，缺少真值时需评估误判。值得借鉴双层评估设计。

## 5. 复现与延伸阅读

论文列出 [项目入口](https://github.com/google-research/harness2)。复现需固定执行模型、初始框架、任务划分与总词元预算。此次未运行项目。
