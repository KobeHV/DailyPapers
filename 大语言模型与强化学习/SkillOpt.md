---
title: "SkillOpt: Executive Strategy for Self-Evolving Agent Skills"
method_name: SkillOpt
year: 2026
venue: arXiv
tags: [daily-papers, agent]
image_source: local
arxiv_html: https://arxiv.org/html/2605.23904
created: 2026-12-21
---

# SkillOpt: Executive Strategy for Self-Evolving Agent Skills

作者 / 机构：Yifan Yang, Ziyang Gong, Weiquan Huang, Qihao Yang, Ziwei Zhou, Zisu Huang, Yan Li, Xuemei Gao, Qi Dai, Bei Liu, Kai Qiu, Yuqing Yang, Dongdong Chen, Xue Yang, Chong Luo，Microsoft、上海交通大学、同济大学、复旦大学。  
发表时间 / 会议：arXiv 预印本，记录日期 2026-05-22。  
论文 / 代码链接：[论文](https://arxiv.org/abs/2605.23904) · [HTML](https://arxiv.org/html/2605.23904)

## 0. 速览

- **一句话总结**：SkillOpt 将[[智能体技能|技能文档]]作为冻结代理的可优化外部状态，用受限编辑和验证门控迭代改进。
- **核心贡献**：把成功与失败轨迹转成结构化增删改，按预算合并编辑。仅接受验证分数严格提升的版本，保留拒绝记录并在轮次间汇总。
- **主要结论**：表 1 的 52 个模型、基准与执行框架组合中，SkillOpt 均为最佳或并列最佳。GPT-5.5 直接对话的 SpreadsheetBench 从 41.8 升至 80.7。

## 1. 研究背景与问题定义

技能文档可为冻结模型提供可复用操作步骤。一次性生成或无约束改写可能破坏已有有效规则，且容易适配单个案例。

## 2. 核心方法

图 1 展示从轨迹到技能文档的优化。训练轨迹按成功和失败分组，由优化器提出增删改，合并后按编辑预算截断。选择集分数严格提升才接收候选，拒绝记录提供负反馈，跨轮慢更新汇总规律。

![图 1](assets/SkillOpt-fig1.png)

*图 1。有界编辑和验证门控构成技能优化流程。 来源：[论文原文](https://arxiv.org/html/2605.23904)。*

## 3. 实验设置与结果

表 1 在六个基准、七个模型与三种执行方式的部分组合上比较技能方法。表 3 检查学习率、拒绝缓冲与慢更新。论文还报告跨模型、跨执行框架和邻近数学任务的迁移。

## 4. 局限与个人思考

技能可作为独立审计和部署的文本产物，验证门控提供明确的接受条件。反复选择会消耗验证集信息，开放任务的评分可靠性也是限制。训练优化器和多轮采样仍有成本。应在独立测试集检验迁移。

## 5. 复现与延伸阅读

可按论文的训练、选择、测试三划分复现优化环。默认设置包括每步 40 条轨迹、大小为 8 的反思批次与余弦编辑预算。此次未核实公开实现或运行成本。
