---
title: "DexEngine: Scaling Human Demonstrations into Physically Executable Whole-Robot Data"
method_name: DexEngine
arxiv_id: "2611.33579v1"
authors: [Wongyun Yu, Honggeun Kim, Donguk Lee, Minchan Kim, Kyoung Whan Choe, Minsu Cho]
year: 2026
tags: [dexterous-manipulation, contact-simulation, sim-to-real]
language: zh
image_source: local
arxiv_html: https://arxiv.org/html/2611.33579v1
created: 2026-11-30
---

# DexEngine: Scaling Human Demonstrations into Physically Executable Whole-Robot Data

作者为 Wongyun Yu、Honggeun Kim、Donguk Lee、Minchan Kim、Kyoung Whan Choe 和 Minsu Cho，机构为 POSTECH 与 RLWRLD。2026-11-25 发布 arXiv v1。 [论文 v1](https://arxiv.org/html/2611.33579v1) · [代码](https://github.com/wongyun-yu/DexEngine) · [数据](https://huggingface.co/datasets/Wongyun/DexEngine)

## 0. 速览

- **一句话总结**　先把人类演示布置到双臂真正够得到的位置，再用残差 RL 修正接触，生成可训练的臂手控制数据。
- **核心贡献**　① 将场景放置与连贯手臂 IK 提到接触修正之前。② 手腕空间残差策略在随机起点复用手臂参考，最多共用一个策略修正 64 个片段。③ 从九个人类手物数据集生成四类灵巧手的动作、深度和接触数据。
- **主要结论**　表 4 在三项模拟任务的未见放置上，GR00T N1.7 使用修正数据达到 50%，纯运动学数据为 5%。表 5 在 Wuji 2 真机上，中训使未见放置的平均成功率从 0% 升到 27%，每个任务每档只有五次试验。 [论文 §4](https://arxiv.org/html/2611.33579v1#S4)

## 1. 研究背景与问题定义

人手演示提供手与物体的位姿序列，缺少机器人关节动作。纯运动学重定向可能得到看似到位的指尖，却推不动目标物体。浮动手仿真可以约束接触结果，但后接机械臂会遇到工作空间、碰撞、关节限位和动作连续性问题。目标是产生可由整机执行的轨迹，并尽量复现演示的物体运动。 [论文 §2–3](https://arxiv.org/html/2611.33579v1#S3)

## 2. 核心方法

1. **处理输入。** 将手、物体与支撑平面放在一致的坐标系中，切成每只手至多操作一个主要物体的片段，并剔除捕获异常。
2. **搜索可达场景。** 先得到重定向的手部姿态，再对场景作平移和绕竖直轴旋转。可达性图快速过滤候选，再用跨帧的 IK 路径与速度约束得到臂手参考。解必须连续，否则相似的手腕位姿可能对应跳变的机械臂关节。
3. **修正物理。** [残差强化学习](../_概念/2-强化学习/残差强化学习.md) 在手腕目标与指关节参考上加残差，手臂由微分 IK 跟随。随机起点沿已有手臂参考复位，降低跨 IK 分支的风险。物体轨迹跟踪是核心优化目标，仿真用于判断接触动作能否实现。
4. **记录和增强。** 在修正轨迹上记录机器人观测、目标动作、接触力及物体状态，并渲染双目 RGB-D 与外部视角。仿真重放用于位姿增强，外观变化另行渲染。

![图 2 · DexEngine 从可达摆放、运动学参考到物理修正的流程](assets/2611.33579v1-fig2.png)

*图 2。上半部分的红圈标出运动学参考里的穿透，绿圈标出物理修正后的接触。下半部分的 65K 是轨迹数，325K 计入外观增强后的 episode，两个规模口径应分开。 [原文 PDF 第 2 页](https://arxiv.org/pdf/2611.33579v1#page=2)*

## 3. 实验设置与结果

| 对照 | 结果 | 比较条件 |
|---|---|---|
| 数据生成成本，表 2 | 3.9 GPU 分钟/片段，ADD-AUC 0.90 | SharpA、同一组 64 个 TACO 片段、单策略共享，L40S。时间只计该组的 RL 训练 |
| IK 复位消融，表 3 | 0.832 → 0.900 ADD-AUC | 同为手腕残差，将每次重新求 IK 改为从连续参考复位，按 best-of-64 计 |
| GR00T 仿真，表 4 | 修正数据 65% / 50%，纯运动学数据 6% / 5% | 三项任务的训练放置 L0 / 未见放置 L1，同源片段 |
| GR00T 真机，表 5 | 中训 73% / 27%，无中训 20% / 0% | RB-Y1 与 Wuji 2，三项任务各用一个片段，每档每任务五次 |

在相同的 40K 微调步数下，仿真 L1 成功率从 50% 升到 57%。真机开环重放在 L0/L1 的平均成功率为 87%/80%，说明记录动作可转移的比例高于学习策略在新放置中的成功率。数据总量约 65,000 条轨迹和 325,000 个渲染 episode，分别约 116 和 578 小时。 [论文表 1–5](https://arxiv.org/html/2611.33579v1#S4)

## 4. 局限与个人思考

作者报告只有约三分之一的片段形成机器人数据，固定底座和躯干限制可行场景。表 4 的测试场景经过“正确轨迹可重放成功”筛选，因此量化的是可执行场景中数据源的差别。表 5 的真机数据支持迁移信号存在，单片段与少量试验仍不足以判断不同物体或新任务上的稳健性。下一轮有信息增益的比较应分别在未见物体、未见片段与未见场景摆放上报告结果。 [论文 §4.2–5](https://arxiv.org/html/2611.33579v1#S4)

## 5. 复现与延伸阅读

代码和数据分别由作者发布，数据以 LeRobot v2.1 形式记录。复现可以先固定一批可用的人手片段，分别比较运动学回放、浮动手修正后接臂、臂手一体修正，再用相同训练预算对比下游策略。SPIDER 是表 2 与表 4 的参照。此笔记基于论文与官方入口的静态核对。 [代码](https://github.com/wongyun-yu/DexEngine) · [数据](https://huggingface.co/datasets/Wongyun/DexEngine) · [项目页](https://wongyun-yu.github.io/dexengine/)

