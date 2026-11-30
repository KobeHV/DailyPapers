---
title: "La-JEPA: Compact Robot Policies with Latent World Modeling"
method_name: La-JEPA
arxiv_id: "2611.08156v2"
authors: [Mateo Clémente, George Z. Xue, Amin Abyaneh, Liheng Ma, Rui Heng Yang, Tongtong Cao, Zhanguang Zhang, Yingxue Zhang]
venue: arXiv
year: 2026
tags: [jepa, world-action-model, robot-policy]
language: zh
image_source: local
arxiv_html: https://arxiv.org/html/2611.08156v2
created: 2026-11-30
---

# La-JEPA: Compact Robot Policies with Latent World Modeling

Mateo Clémente、George Z. Xue、Amin Abyaneh 等，机构为 Huawei Technologies、University of Toronto、McGill University 和 Mila。2026-11-05 首发，本文使用 2026-11-20 的 v2。 [论文 v2](https://arxiv.org/html/2611.08156v2) · [官方代码](https://github.com/mt-clemente/lajepa)

## 0. 速览

- **一句话总结**　La-JEPA 在预训练视觉特征上联合学未来潜状态和机器人动作，部署时只生成动作。
- **核心贡献**　① 利用 V-JEPA 2.1 特征，从头训练负责未来预测和动作生成的两个 DiT。② 用注意力掩码限制动作分支只能读取当前观测特征，再通过未来预测损失改善共享观测表征。③ 同时给出扰动基准、闭环真机和策略调用延迟对照。
- **主要结论**　相同 20 项 RoboTwin 任务、在干净示范训练后迁移到随机场景，La-JEPA B 为 56.5%，JEPA-WAM 为 36.9%。四个 Franka 实验的 La-JEPA 平均 17.5/20，π0.5 为 17.25/20。 [论文表 3、表 5](https://arxiv.org/html/2611.08156v2#S5)

## 1. 研究背景与问题定义

生成型世界模型能引入规模化视觉预训练，但逐步生成新帧会增加部署成本。论文研究如何使用 [世界动作模型](../_概念/3-机器人策略/世界动作模型.md) 的未来监督，同时把推理保留为紧凑的动作预测。输入是多视角图像、语言和本体感知，输出一段连续控制动作。作者所说的无具身预训练指训练策略时未用目标示范以外的机器人数据，视觉和语言编码器本身经过预训练。 [论文 §2–3](https://arxiv.org/html/2611.08156v2#S3)

## 2. 核心方法

**特征与分支。** V-JEPA 2.1 ViT-L 分相机编码近期观测与后续帧，得到上下文和未来潜特征，FLAN-T5 提供语言条件，本体状态投影为额外 token。World DiT 读取当前和带噪未来特征，Action DiT 读取带噪动作。动作查询可关注当前观测和动作 token，不能直接读未来特征；未来损失通过共享的 World DiT 参数影响当前表征。

![图 2 · La-JEPA 架构与未来特征编码](assets/2611.08156v2-fig2.png)

*图 2。左图中央的掩码决定动作查询可见什么，右图把当前帧编码和未来时序窗口分开。部署时去掉未来 token 后仍能计算动作分支所需的上下文。 [原文 PDF 第 4 页](https://arxiv.org/pdf/2611.08156v2#page=4)*

**联合流匹配。** 对未来嵌入 $z_{\rm fut}$ 和动作块 $A$ 分别采样噪声 $\epsilon_f,\epsilon_a$ 与混合时间，预测从噪声到目标的速度向量 $\hat v_f$ 和 $\hat v_a$。论文式 2 的两项各对对应元素取均值。

$$
\mathcal L=\mathbb E\!\left[\operatorname{MSE}(\hat v_f,z_{\rm fut}-\epsilon_f)+\operatorname{MSE}(\hat v_a,A-\epsilon_a)\right].
$$

推理时仅运行上下文与动作路径，缓存观测侧 KV，使用 Euler 积分从动作噪声生成动作。执行其中前一部分，得到新观测后再生成下一块。 [论文 §3.2](https://arxiv.org/html/2611.08156v2#S3.SS2)

## 3. 实验设置与结果

| 对照 | La-JEPA | 基线 | 协议 |
|---|---:|---:|---|
| RoboTwin 2.0 clean-to-clean | 95.2% | JEPA-WAM 79.9% | 相同 20 任务，干净示范 |
| RoboTwin 2.0 clean-to-randomized | 56.5% | JEPA-WAM 36.9% | 同一模型进入随机外观、杂物等条件 |
| 四项真机任务平均 | 17.50/20 | π0.5 17.25/20 | 水果、放方块、Push T、餐具操作 |
| 策略调用延迟 | 25.16 ms | π0.5 71.89 ms | 表 5 的基准调用延迟，闭环执行另有开销 |

正文图 3 拆分未来监督、V-JEPA 表征和增强或编码器适配的贡献。LIBERO-Plus 比较同时区分官方发布的 prompt 和去掉扰动元数据后的 prompt，报告结果时需对应其版本。 [论文 §4–5](https://arxiv.org/html/2611.08156v2#S5)

## 4. 局限与个人思考

最干净的证据是同一 20 项任务的 RoboTwin 对照与移除未来预测的消融。作者指出 clean-only RoboTwin 数据上放大模型的收益有限，完整训练数据下才出现清晰的规模趋势。真机四任务支持紧凑策略的可行性，平均分差和试验量难以说明更广泛平台上的排序。拿它做 VLA 研究时，最有信息量的新增实验是固定视觉骨干和训练数据，只改变未来预测目标，并且同时报告动作延迟、指令依赖和扰动成功率。 [论文图 3、§5–6](https://arxiv.org/html/2611.08156v2#S6)

## 5. 复现与延伸阅读

官方仓库提供实现入口。先在同一组 clean-trained 任务对照单纯动作训练和联合未来监督，再测试相同相机扰动和清洗后的语言指令。记录总部署参数与可训练参数，以及策略调用和真实执行时钟。V-JEPA 2 可作为推理时显式在潜空间规划的对照。此笔记核对了论文与官方复现入口。 [代码](https://github.com/mt-clemente/lajepa) · [V-JEPA 2](https://arxiv.org/abs/2506.09985)

