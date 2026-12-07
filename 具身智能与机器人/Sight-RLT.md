---
title: "Sight-RLT: Control-Oriented RL Tokens from Vision-Language-Action Models"
method_name: Sight-RLT
authors: [Zixuan Huang, Yanxiang Ma, Jianyuan Guo, Jiaqi Liu, Leyang Wang, Jiahang Bai, Ze Chen, Kaixin Liu, Erjin Zhou, Chang Xu]
year: 2026
venue: arXiv
tags: [VLA, robot-learning, RL]
image_source: online
arxiv_html: https://arxiv.org/html/2612.07033v1
created: 2026-12-07
---

# Sight-RLT

香港城市大学、悉尼大学、Dexmal。2026 年 12 月 4 日提交 v1。[原论文](https://arxiv.org/html/2612.07033v1)。

## 0. 速览

- **一句话总结**：从冻结 VLA 抽取可用于精细操作的紧凑状态，让小型在线 RL 策略修正基础模型动作。
- **核心贡献**：直接按通道池化隐藏特征，用示范动作训练 Action-Q 补足局部线索，再把两路与同一控制上下文分别编码后融合。
- **主要结论**：对 RLT，ManiSkill-Fine 已见和未见初态的相对改进分别为 22.3% 和 26.7%。实机三项任务平均成功率从 53.3% 到 67.8%，每方法、每任务 30 次测试。[原文 §6](https://arxiv.org/html/2612.07033v1#S6)。

## 1. 研究背景与问题定义

插接对相对位置和姿态的小变化敏感，但总体特征重建损失可能对这些变化不敏感。模型接收视觉、语言和本体状态，冻结的 [[VLA]] 生成参考动作块。学习问题是在有限交互下给末端操作生成更可靠的修正，同时保留基础策略已有能力。

## 2. 核心方法

全局支路对有效前缀 token 按通道求均值，无需额外拟合重建器。Action-Q 在相机视角和完整前缀中用动作监督学习有范围的注意力读出，以补充平均会弱化的局部线索。演员和价值网络先分别结合本体状态与动作块，再融合两路表示。在线更新仅作用于演员和价值网络，视觉语言主干与参考动作专家冻结。

![Sight-RLT 原论文图 2](https://arxiv.org/html/2612.07033v1/hole_pipeline_7.png)

*图 2。左侧输出参考动作块，中间对比直接池化和 Action-Q，右侧两支路在同一控制上下文下融合。在线更新范围在最右侧标出。[原图](https://arxiv.org/html/2612.07033v1#S1.F2)。*

## 3. 实验设置与结果

ManiSkill-Fine 用四种精细操作考查在线改进，读出方案共享示范、初始化权重和交互预算。每次训练含 500 回合并按五个种子汇总。相对 RLT 的 22.3% 和 26.7% 是相对增幅。实物使用双 ARX5 和三台 D405。Block、Charger、Cable 的成功率分别为 46.7%、73.3%、83.3%，RLT 为 30.0%、63.3%、66.7%。基础 π₀.₅ 的三任务平均为 33.3%。[原文 §6.3](https://arxiv.org/html/2612.07033v1#S6.SS3)。

## 4. 局限与个人思考

实机增益覆盖三种精细操作，但流程中部分试验以已持物开局，Block 也由人工切换控制，完整任务的自动性范围有限。几何探针只检验表示是否可读，不能直接说明策略为何成功。后续可固定交互数和演员容量，在不同相机视角或冻结骨干上比较池化单支、Action-Q 单支和双支，并明确统计失败恢复。

## 5. 复现与延伸阅读

原文给出预热数据、在线回合与稀疏成功判分的实验口径，并称代码与基准将发布。此次核对原文，未执行训练。可对照 [[pi0.5]] 和 RL Token，复核冻结 VLA 的同一层、同初态与同交互预算下，特征差异如何改变插接成功率。[RL Token](https://arxiv.org/abs/2604.23073)。
