---
type: concept
aliases: [Low-Rank Gradient Projection, 低秩梯度投影]
---

# LoGRA

## 定义

LoGRA 将全参数训练中的梯度和优化器状态表示在低秩随机投影坐标中，用于降低后训练显存。

## 核心要点

- 行方向投影可写作 $S=GQ$，更新再映回权重空间。矩阵 $Q$ 的秩低于权重输入维度。
- 在 [[PocketRL]] 的对照实现中，LoGRA 采用随机投影。ActGRA 拟合每层输入激活，以保留更多与当前数据相关的梯度信号。

## 代表工作

- [LoGRA 论文入口](https://arxiv.org/html/2611.37942v1#S4)
- [[PocketRL]] 对比相同 RLVR 任务中的随机投影、激活拟合投影和稠密更新。

## 相关概念

- [[可验证奖励]]
- [[强化学习]]

