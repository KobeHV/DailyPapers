---
title: "ArcheOne-3D: Grounding Any 3D Object in the Wild"
method_name: ArcheOne-3D
year: 2026
venue: arXiv
tags: [daily-papers, robotics]
image_source: local
arxiv_html: https://arxiv.org/html/2612.19038
created: 2026-12-21
---

# ArcheOne-3D: Grounding Any 3D Object in the Wild

作者 / 机构：Dingkang Liang, Sifan Tu, Yilin Zhao, Luofei Tan, Xin Zhou, Xianjin Wu, Yiran Guan, Xiang Bai，华中科技大学、ArcheOne AI。  
发表时间 / 会议：arXiv 预印本，记录日期 2026-12-11。  
论文 / 代码链接：[论文](https://arxiv.org/abs/2612.19038) · [HTML](https://arxiv.org/html/2612.19038)

## 0. 速览

- **一句话总结**：ArcheOne-3D 将自然语言指令和可选深度输入映射为带类别的度量三维框。
- **核心贡献**：构建覆盖七类提示的[[三维视觉定位|三维定位数据]]，包含 85.8 万张图像与 850 万组指令响应。统一编码图像、深度、语言和二维提示，直接生成三维框文本。
- **主要结论**：表 3 的无深度域内评估 APD 为 27.3%，API 为 11.2%。加入深度后分别为 66.4% 和 34.9%。在 RoboTwin2.0 清洁环境上，作者报告初始化 VLA 后成功率提高 4.2%。

## 1. 研究背景与问题定义

二维框难以描述物体的度量位置和朝向。类别提示也不足以定位依赖常识或空间关系的目标。本文研究单目图像和语言条件下的三维定位。

## 2. 核心方法

图 2 的数据流程先检查几何有效性和可见性，再生成描述与空间指令，并用模型评估和规则检查筛选。图 3 中 RGB 编码产生视觉词元，可选深度分支提供空间词元。点框提示单独编码，语言模型输出三维框参数及标签。

![图 2](assets/ArcheOne-3D-fig2.png)

*图 2。数据筛选、指令生成和质量控制的顺序。 来源：[论文原文](https://arxiv.org/html/2612.19038)。*

![图 3](assets/ArcheOne-3D-fig3.png)

*图 3。视觉、深度及指令词元进入语言模型生成三维框。 来源：[论文原文](https://arxiv.org/html/2612.19038)。*

## 3. 实验设置与结果

表 3 比较专用检测器和空间多模态模型。加入深度带来明显收益，必须区分有无深度两种条件。下游使用 StarVLA-OFT 设置比较不同初始化，在 LIBERO 与 RoboTwin2.0 清洁环境评估。

## 4. 局限与个人思考

七类指令统一训练和较大数据规模是主要贡献。深度输入显著改善 AP，说明单目几何仍有困难。下游比较支持预训练迁移，但尚不能据此推断真实接触操作的收益。值得借鉴数据构造与质量控制。

## 5. 复现与延伸阅读

论文提供 [代码入口](https://github.com/ArcheOne-AI/ArcheOne-3D)。复现应核对数据许可、深度输入和基础模型版本。此次只核对论文，未运行代码。
