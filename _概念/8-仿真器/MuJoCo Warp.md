---
type: concept
aliases: ["MJWarp"]
language: zh
---

# MuJoCo Warp

## 定义

MuJoCo 的 GPU 加速物理仿真实现，使用 Warp 跑大量并行环境。

## 核心要点

应按实际环境数、模型复杂度和接触负载衡量仿真吞吐，并另外测与训练侧的传输和感知开销。

## 代表工作

[mjlab](https://arxiv.org/abs/2601.22074) 用它作为批量仿真的物理后端。 [官方文档](https://mujoco.readthedocs.io/en/latest/mjwarp/)

## 相关概念

[残差强化学习](../2-强化学习/残差强化学习.md)
