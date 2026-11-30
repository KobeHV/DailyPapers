---
title: "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning"
method_name: "DeepSeek-R1"
authors: ["DeepSeek-AI"]
year: 2025
venue: "Nature"
tags: [reinforcement-learning, reasoning-models, grpo, verifiable-rewards, distillation]
source_version: "arXiv:2501.12948v2"
arxiv_html: "https://arxiv.org/html/2501.12948v2"
zotero_collection: "大语言模型与强化学习"
image_source: local
created: 2026-11-30
---

# DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning

**作者 / 机构**　DeepSeek-AI 团队  
**发表时间 / 期刊**　arXiv v1 提交于 2025-01-22，Nature 在线发表于 2025-09-17（645, 633–638），arXiv v2 修订于 2026-01-04。  
**论文 / 代码**　[arXiv v2 全文](https://arxiv.org/html/2501.12948v2) · [同版 PDF](https://arxiv.org/pdf/2501.12948v2) · [Nature 期刊版](https://doi.org/10.1038/s41586-025-09422-z) · [作者仓库](https://github.com/deepseek-ai/DeepSeek-R1)  
**阅读范围**　主读 arXiv v2 正文，交叉核对期刊版以及评估、蒸馏、训练设置和发布说明。图表编号和训练数字以 v2 为准。

## 0. 速览

- **一句话总结**　从已预训练的 DeepSeek-V3 Base 出发，[[强化学习]]配合[[可验证奖励]]能在省去初始[[监督微调]]的条件下大幅提高可验证任务的正确率。
- **核心贡献**　用 R1-Zero 隔离出直接 RL 路径；用 R1 的分阶段训练展示如何兼顾解题与指令遵循；用[[知识蒸馏]]把筛选后的教师解答迁移给 1.5B–70B 学生。[[GRPO]]沿用 DeepSeekMath 的算法。
- **主要结论**　R1-Zero 的 AIME 2024 pass@1 从 15.6% 到 77.9%，采用 16 次采样投票的 cons@16 为 86.7%。最终 R1 的 AIME 是 79.8%，IFEval 则从 Zero 的 46.6% 到 83.3%。同一 32B 底座下，蒸馏版与直接 RL 版的 AIME 分别为 72.6% 和 47.0%，比较限于论文的两套配方。[§2.3、表 3 与蒸馏分析](https://arxiv.org/html/2501.12948v2#S2.SS3)

## 1. 研究背景与问题定义

[[思维链]]可以作为提示中的演示，也可以成为后训练的监督目标。这两种方式都依赖已有解法的质量。论文把问题改成：给一个具备较强先验的基础模型、难题、答案或测试所构成的验证器，能否让模型通过试错提高一次作答的成功率？

这里的任务单位是一道数学、逻辑或编程题。给定题目，策略生成完整解答。正确性可由数值答案、符号匹配或程序测试给出。模型可以在输出里重试、检查或改用另一条路径，但训练模板已经要求先生成推理再给答案。所谓 Zero 指跳过预训练之后、RL 之前的 SFT 环节。题库、标准答案、测试和格式要求仍是训练输入。[§1、§2.2–2.3](https://arxiv.org/html/2501.12948v2#S1)

## 2. 核心方法

### R1-Zero：同题采样，再用规则评分

1. 以 DeepSeek-V3 Base 初始化策略。同一道题采样 16 条回答，输出模板划分推理与答案。
2. 计算准确性与格式两项奖励。数学题核对最终答案，竞赛代码按测试用例判定。Zero 的推理任务使用规则奖励。
3. 按组内相对奖励做策略更新。初始生成上限为 32,768 token，约 8,200 步后为 65,536，训练共 10,400 步。论文写明每 400 步刷新参考模型。[§2.1–2.3](https://arxiv.org/html/2501.12948v2#S2)

**[[可验证奖励|规则奖励]]（式 4）**

$$
R_{\rm rule}=R_{\rm acc}+R_{\rm format}.
$$

$R_{\rm acc}$ 是最终答案验证得分， $R_{\rm format}$ 是输出结构得分， $R_{\rm rule}$ 是相加得到的训练回报。两项等权。即使中间过程有错，只要验证器接受最后的答案，准确性奖励仍可为正。

**[[GRPO|组内标准化优势]]（式 3）**

$$
A_i=\frac{r_i-\operatorname{mean}(r_{1:G})}{\operatorname{std}(r_{1:G})}.
$$

$r_i$ 是同一道题第 $i$ 条候选的奖励， $G$ 是候选数量， $A_i$ 是相对组内的优势。优势基线来自同题样本，省去一个单独训练的价值模型。只看策略梯度的优势项，当一组候选的奖励相同，组内无法提供优劣信号。公开公式未展开零方差的实现处理。

**[[GRPO|裁剪策略目标与参考策略约束]]（式 1–2 的紧凑写法）**

$$
\begin{aligned}
\rho_i &= \frac{\pi_\theta(o_i\mid q)}{\pi_{\rm old}(o_i\mid q)},\qquad
u_i = \frac{\pi_{\rm ref}(o_i\mid q)}{\pi_\theta(o_i\mid q)},\\
J(\theta) &= \mathbb E_{q,o_{1:G}\sim\pi_{\rm old}(\cdot\mid q)}
\left[\frac{1}{G}\sum_{i=1}^G
\left(\min\left\{\rho_i A_i,\operatorname{clip}(\rho_i,1-\varepsilon,1+\varepsilon)A_i\right\}
-\beta(u_i-\log u_i-1)\right)\right].
\end{aligned}
$$

$q$ 来自训练题目分布， $o_i$ 是候选输出， $\pi_\theta$ 是正在更新的策略， $\pi_{\rm old}$ 生成本批样本， $\pi_{\rm ref}$ 是用于正则化的参考策略。 $\rho_i$ 是新旧策略概率比， $\varepsilon$ 控制裁剪区间， $\beta$ 控制 KL 惩罚权重。裁剪限制样本带来的过激更新，KL 项约束策略相对于参考模型的偏离。这里保留原文紧凑符号，避免把它等同于训练框架的逐 token 实现细节。[§2.1](https://arxiv.org/html/2501.12948v2#S2.SS1)

### R1：用四个阶段兼顾解题与可用性

1. **冷启动 SFT → Dev1。** 从 R1-Zero 的候选中筛选并经 DeepSeek-V3 与人工改写、核查，得到数千条可读长推理解答，在 V3 Base 上训练。
2. **推理 RL → Dev2。** 在 Dev1 上使用规则奖励，并加入语言一致性奖励，以推理文本中目标语言词占比计分。语言更一致与推理分数之间存在取舍。
3. **[[拒绝采样]]与混合 SFT → Dev3。** 从 Dev2 采样并筛选推理解答，结合通用数据，得到约 80 万条监督样本。图 2 中第二次 SFT 从 V3 Base 训练 Dev3，Dev2 的贡献是生成训练数据。
4. **混合奖励 RL → R1。** 推理数据用规则奖励，通用数据用偏好模型与格式奖励，同时考虑语言一致性。帮助性主要看最终答复，安全性评估覆盖推理与答复。第二轮共 1,700 步，通用指令及偏好奖励集中在最后 400 步。[§3、图 2](https://arxiv.org/html/2501.12948v2#S3)

![图 2 · DeepSeek-R1 多阶段训练流程](assets/2501.12948v2-fig2.png)

*图 2。最左支路是 R1-Zero，主要作用之一是提供冷启动候选。特别留意 Dev2 到 Dev3 之间的数据箭头，以及 Dev3 上方指向第二次 SFT 的 V3 Base。[arXiv v2 原图，第 6 页](https://arxiv.org/pdf/2501.12948v2#page=6)*

**蒸馏。** 复用筛选后的约 80 万条监督样本，对 Qwen 或 Llama 学生做 SFT。学生通过模仿教师解答获得部分推理能力，公开蒸馏配方未再加入 RL。[作者模型发布说明](https://github.com/deepseek-ai/DeepSeek-R1)

## 3. 实验设置与结果

**评估与去污染。** 作者在标准推理评估中使用温度 0.6、top-p 0.95，生成上限为 32,768 token。每道 AIME 和 GPQA 题生成 64 次以估计 pass@1。作者报告对预训练和后训练数据做 10-gram 去重，数学后训练题来自 2023 年前的竞赛，同时承认字符串匹配可能漏掉改写版本。[v2 评估设置](https://arxiv.org/html/2501.12948v2#A4.SS1)

**R1-Zero 的训练曲线。** 同一训练轨迹上，AIME 2024 pass@1 从 **15.6% 到 77.9%**，增加 **62.3 个百分点**。16 次采样按最终答案投票得到 **86.7%**。pass@1 表示随机抽一次生成答对的概率，评估中可以采多次，以正确率均值估计它。cons@16 表示将 16 次生成合并成一个最终答案，额外消耗推理算力。[§2.3、图 1](https://arxiv.org/html/2501.12948v2#S2.SS3)

![图 1 · R1-Zero 的 AIME 准确率和训练集平均回复长度](assets/2501.12948v2-fig1.png)

*图 1。左图分别画单次成功率和 16 次投票成绩，右图用训练集输出衡量平均长度。约 8,200 步时生成上限也变了，后段曲线不能当成固定长度约束下的实验。[arXiv v2 原图，第 4 页](https://arxiv.org/pdf/2501.12948v2#page=4)*

**四阶段检查点。** 下表是正文表 3 的节选。Zero 是独立训练支路，可作参照，Dev1–Dev3 才是 R1 路线的中间模型。

| 基准与口径 | R1-Zero | Dev1 | Dev2 | Dev3 | R1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| AIME 2024，pass@1 | 77.9 | 59.0 | 74.0 | 78.1 | 79.8 |
| LiveCodeBench，pass@1（CoT） | 50.0 | 57.5 | 63.5 | 64.6 | 65.9 |
| IFEval，Prompt Strict | 46.6 | 71.7 | 72.0 | 78.1 | 83.3 |
| AlpacaEval 2.0，长度控制胜率 | 24.7 | 50.1 | 55.8 | 62.1 | 87.6 |
| GPQA Diamond，pass@1 | 75.8 | 66.1 | 70.7 | 71.2 | 71.5 |

冷启动后的 Dev1 有更高的指令遵循分数，但数学分数低于走完整 RL 路线的 Zero。沿 R1 分支，第一轮 RL 后 AIME 增 **15.0** 个百分点，第二轮 RL 后 AlpacaEval 胜率增 **25.5** 个百分点，同时 AIME 仅增 **1.7** 个百分点。两轮 RL 改变了不同维度，最终 R1 在 GPQA 上仍低于 Zero。[正文表 3 与 §4](https://arxiv.org/html/2501.12948v2#S4)

**外部基线。** R1 与 o1-1217 的 AIME 2024 为 79.8 对 79.2，LiveCodeBench 为 65.9 对 63.4，GPQA Diamond 为 71.5 对 75.7，SimpleQA 为 30.1 对 47.0。论文说明 o1-1217 采用其公开结果，因此这些分数概括当时的相对表现。统一推理预算下的效率仍需单独验证。[v2 评估与基线](https://arxiv.org/html/2501.12948v2#A4.SS1)

**同底座的蒸馏对照。** Qwen2.5-32B-Base 在直接 RL 配方下取得 AIME 47.0、LiveCodeBench 40.2。使用 R1 样本蒸馏得到 72.6、57.2。这个对照固定了学生底座，但训练数据、监督强度和教师生成成本不同，支持在能访问强教师的条件下优先考虑蒸馏。[v2 蒸馏分析](https://arxiv.org/html/2501.12948v2#A6.SS1)

## 4. 局限与个人思考

- **判决：值得精读。** 最值得学的是如何把可验证任务、组内采样和分阶段训练组合起来。DeepSeekMath 已提出 GRPO，STaR 已通过正确答案筛选来训练模型自举推理。这里的实际增量是，在强通用底座上跳过初始 SFT，建立大规模规则 RL 的训练证据，再把解题轨迹用于冷启动、分阶段 SFT 和蒸馏。[DeepSeekMath](https://arxiv.org/abs/2402.03300) · [STaR](https://arxiv.org/abs/2203.14465) · [v2 §2–3](https://arxiv.org/html/2501.12948v2#S2)
- **最强证据是性能轨迹。** 图 1 的 pass@1 长程提升在上限改动之前就发生，支持 RL 改善这个底座在可验证题上的输出表现。回头检查、尝试替代解法则属于可观察的文本行为。表 2 的单条回溯示例没有独立鉴定步骤正确率，也不能从文本判断模型是否形成了全新的内部推理机制。[图 1、表 2](https://arxiv.org/html/2501.12948v2#S2.SS3)
- **长度与能力需要对照。** 长输出可能增加检查机会，也可能只是复述或绕路。要鉴别二者，可以在相同生成预算、同一验题器和未见题集上比较各检查点，同时报告正确率、平均 token 数及准确率随预算的变化。后期的预算调整使图 1 单独承担不了这项归因。[§2.1、§2.3](https://arxiv.org/html/2501.12948v2#S2)
- **四阶段结果可定位收益，组件归因仍受限。** 比较 Zero 和 Dev1 同时换了训练路径与阶段，无法将 AIME 的差异单独归因于冷启动。Dev2 到 Dev3 又同时改变了数据与优化方式。论文有组内算法和语言一致性等针对性分析，孤立比较完整配方的每项贡献仍需匹配底座、数据和预算。[图 2、表 3](https://arxiv.org/html/2501.12948v2#S3)
- **迁移到开放任务的瓶颈是验证。** 作者报告，偏好模型训练继续进行时可能出现[[奖励劫持]]，即奖励升高而外部任务指标下降。开放写作、真实软件工程和工具调用中，反馈可能昂贵或依赖代理指标。论文也列出结构化输出、工具使用、过度推理和非中英语言混用等限制。[§3.2.2、§6](https://arxiv.org/html/2501.12948v2#S6)

## 5. 复现与延伸阅读

- **可直接验证的是推理和评测。** 作者发布了 R1、R1-Zero 与六款蒸馏权重，提供推理入口、公开使用指南和部分数据样例。arXiv v2 的发布说明仍有数据地址占位符，期刊版明确描述公开的是训练数据样例。公开材料不足以按原样重跑全量训练。本次核对了论文、模型发布与推理入口，未运行模型。[GitHub](https://github.com/deepseek-ai/DeepSeek-R1) · [模型权重](https://huggingface.co/deepseek-ai/DeepSeek-R1) · [期刊版数据及代码声明](https://doi.org/10.1038/s41586-025-09422-z)
- **复现时区分两个问题。** 检查学生蒸馏的收益，可以在同一小模型底座上比较直接 RL 与教师 SFT。检查更强基础模型的上限，则应加上可验证任务、生成预算控制和外部留出集。作者估计所列 R1-Zero、SFT 数据生成和 R1 主训练合计约 14.7 万 H800 GPU 小时，按每小时 2 美元折算 29.4 万美元，口径不含底座预训练和全部研究试验。[v2 训练成本说明](https://arxiv.org/html/2501.12948v2#A2.SS4.SSS4)
- **延伸阅读。** DeepSeekMath 可用来追溯 GRPO 及其数学任务背景。STaR 可对照“采样、验证、监督”的自举路线。Yue 等人则比较了 RL 前后由多次采样揭示的能力边界，适合用来区分“高概率地抽到正确解”与“扩展能解的问题集合”。[DeepSeekMath](https://arxiv.org/abs/2402.03300) · [STaR](https://arxiv.org/abs/2203.14465) · [Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?](https://arxiv.org/abs/2504.13837)
