---
title: "π0.5: a Vision-Language-Action Model with Open-World Generalization"
method_name: "π0.5"
arxiv_id: "2504.16054v1"
authors: ["Intelligence, Physical", "Black, Kevin", "Brown, Noah", "Darpinian, James", "Dhabalia, Karan", "Driess, Danny", "Esmail, Adnan", "Equi, Michael", "Finn, Chelsea", "Fusai, Niccolo", "Galliker, Manuel Y.", "Ghosh, Dibya", "Groom, Lachy", "Hausman, Karol", "Ichter, Brian", "Jakubczak, Szymon", "Jones, Tim", "Ke, Liyiming", "LeBlanc, Devin", "Levine, Sergey", "Li-Bell, Adrian", "Mothukuri, Mohith", "Nair, Suraj", "Pertsch, Karl", "Ren, Allen Z.", "Shi, Lucy Xiaoyang", "Smith, Laura", "Springenberg, Jost Tobias", "Stachowicz, Kyle", "Tanner, James", "Vuong, Quan", "Walke, Homer", "Walling, Anna", "Wang, Haohuan", "Yu, Lili", "Zhilinsky, Ury"]
venue: arXiv
year: 2025
tags: [vla, mobile-manipulation, open-world-generalization]
language: zh
image_source: local
arxiv_html: https://arxiv.org/html/2504.16054v1
created: 2026-11-30
---

# π0.5: a Vision-Language-Action Model with Open-World Generalization

Physical Intelligence，Kevin Black、Noah Brown、James Darpinian 等。2025-04-22 在 arXiv 首发。 [论文及完整署名](https://arxiv.org/abs/2504.16054v1) · [官方代码和权重入口](https://github.com/Physical-Intelligence/openpi)

## 0. 速览

- **一句话总结**　π0.5 用异构数据教同一个 [VLA](../_概念/3-机器人策略/VLA.md) 做语义子任务预测和连续动作控制，让移动机械臂在新家庭里完成整理任务。
- **核心贡献**　① 用静态和移动机器人、网页图文与高层子任务数据共同训练。② 先预测当前语义子任务，再以它为条件生成 [动作块](../_概念/3-机器人策略/动作块.md)，让长流程调度与低层控制共享知识。
- **主要结论**　论文在三个未参与训练的家庭，用放回抽屉、收衣物、收餐具等任务检验转移。受控的实体样板家庭环境里，跨本体数据消融表现下降。原文使用任务进度评价，部分完成可计分。 [论文 §V](https://arxiv.org/html/2504.16054v1#S5)

## 1. 研究背景与问题定义

在新家执行“整理房间”需要先理解房间和物品，再决定该做哪一步，同时应付双臂操作和移动。仅靠目标机器人在有限场景采集示范，语义覆盖和接触经验都容易成为瓶颈。论文输入为一个或多个相机视图、机器人本体状态及任务指令，输出语义子任务与随后执行的连续动作块。动作涉及车体和机械臂等自由度，具体维数随本体变化。 [论文 §III–IV](https://arxiv.org/html/2504.16054v1#S4)

## 2. 核心方法

**混合预训练与目标后训练。** 同一骨干接收移动家务示范、多环境的非移动机器人数据、实验室跨本体数据、视觉语言数据和高层子任务预测样本。预训练用 FAST 符号表示动作，网页数据提供描述和空间定位目标。后训练聚焦移动操作与多样环境，加入逐步口头指令，省略实验室跨本体子集。连续动作专家通过流匹配工作，语义文本与离散动作监督来自 token 预测。

![图 3 · π0.5 的预训练和双层推理](assets/2504.16054v1-fig3.png)

*图 3。左边体现同一个骨干怎样从网页标注和机器人动作学习。右边虚线显示高层预测的子任务如何进入连续动作专家的条件。 [原文图 3](https://arxiv.org/html/2504.16054v1#S2.F3)*

训练式可概括为 $\mathcal L=\mathcal L_{\rm token}+\alpha\mathcal L_{\rm flow}$。前者在适用样本上预测文本或离散动作，后者回归带噪动作块的速度场，$\alpha$ 是权重。两种动作表示间使用注意力屏蔽。闭环推理收到高层指令后先生成当前子任务，再依据子任务和观测预测可执行的连续动作块。 [论文 §IV-B 与公式 1](https://arxiv.org/html/2504.16054v1#S4.SS2)

## 3. 实验设置与结果

| 证据 | 可读出的结论 | 比较条件 |
|---|---|---|
| 图 7，真实家庭 | 在新场景完成放物品、收衣物和收餐具任务的多步操作 | 三个未见家庭，用每任务与环境 10 次试验的平均任务进度 |
| 图 10，训练数据消融 | 去掉多环境非移动机器人数据或实验室跨本体数据会降低四项整理任务进度 | 受控实体样板家庭，每策略每任务 10 次 |
| 图 11 与图 13，语言和层级 | 网页数据对分布外指令对象及高层任务有帮助。保留高层监督、部署时走纯低层路径的版本仍较强 | 图 13 以相近的低层控制器考察不同高层策略 |

展示里有 10–15 分钟的清理过程，论文 §V-A 的多项目量化试验中，不少任务约 2–5 分钟。解读时应同时记录这一时长口径和任务进度口径。 [原文图 7、10、11、13](https://arxiv.org/html/2504.16054v1#S5)

## 4. 局限与个人思考

最有价值的是它把本体、场景与任务语义的转移放进了真实家庭，并用受控场景的消融解释来源。图 13 的 implicit HL 结果表明，显式规划和训练阶段的子任务监督各有贡献，且后者已经能带来相当一部分收益。三个家庭对新环境提供了直接证据，仍不足以估计广泛家庭部署的失败分布。做类似实验时应同时记录整段完成率、部分进度，以及“选错子任务”和“选对却做不到”分别占多少。 [论文 §V-A、§V-E](https://arxiv.org/html/2504.16054v1#S5)

## 5. 复现与延伸阅读

官方 OpenPI 提供 π0.5 检查点和微调入口。先在一类本体固定相机、动作空间、归一化和重规划频率，比较有无显式语义子任务的同数据策略，再放开未见环境。与 RECAP 并读，可把开放场景预训练和部署后使用真机经验改进串起来。此笔记核对了论文与官方复现入口。 [OpenPI](https://github.com/Physical-Intelligence/openpi) · [RECAP](https://arxiv.org/abs/2511.14759)

