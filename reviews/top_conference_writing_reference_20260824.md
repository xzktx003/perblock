# 低比特大模型量化顶会论文写作与实验组织参照

日期：2026-08-24

## 1 使用范围

本文档只总结已经正式发表于 ICLR 或 NeurIPS、且具有公开实现的代表性量化论文。它服务于本仓库论文的行文组织、实验顺序和证据标准，不把不同位宽、硬件格式或训练预算下的数字直接拼入同一公平比较表。AutoRound 与本仓库关系直接，但其论文发表于 EMNLP Findings 2024，因此只作为算法基线参照，不冒充 ICLR、ICML 或 NeurIPS 论文。

## 2 论文组织参照

### 2.1 GPTQ，ICLR 2023

- 正式论文：[GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](https://arxiv.org/pdf/2210.17323)
- 官方实现：[IST-DASLab/gptq](https://github.com/IST-DASLab/gptq)
- 结构：引言，相关工作，背景，算法，实验验证，总结与局限，附录。
- 行文逻辑：先解释二阶量化中阻碍大模型扩展的计算瓶颈，再逐步推导简化；实验从小模型上的算法精度验证开始，随后展示规模扩展、完整模型族 PPL、极低位宽稳定性、零样本任务和端到端运行性能。
- 可借鉴点：实验章节开头先给出路线图；机制验证、规模验证、任务验证和部署验证各自回答不同问题，不在一张表中承担全部论证。

### 2.2 OmniQuant，ICLR 2024 Spotlight

- 正式论文：[OmniQuant: Omnidirectionally Calibrated Quantization for Large Language Models](https://proceedings.iclr.cc/paper_files/paper/2024/file/c6483c8a68083af3383f91ee0dc6db95-Paper-Conference.pdf)
- 会议页面：[ICLR 2024 poster](https://iclr.cc/virtual/2024/poster/19323)
- 官方实现：[OpenGVLab/OmniQuant](https://github.com/OpenGVLab/OmniQuant)
- 结构：引言，相关工作，方法，实验，结论；算法细节、更多消融、训练成本及完整表格进入附录。
- 行文逻辑：把方法压缩为两个职责明确的组件，主文先给整体目标和优化方式，再分别解释组件；实验先统一设置，再按主结果、分析和成本组织。
- 可借鉴点：主文只保留影响核心判断的消融，完整模型和位宽矩阵移到附录；每个组件名称应对应一个可单独验证的技术问题。

### 2.3 QuaRot，NeurIPS 2024

- 正式论文：[QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs](https://proceedings.neurips.cc/paper_files/paper/2024/file/b5b939436789f76f08b9d0da5e81af7c-Paper-Conference.pdf)
- 会议页面：[NeurIPS 2024 abstract](https://proceedings.neurips.cc/paper_files/paper/2024/hash/b5b939436789f76f08b9d0da5e81af7c-Abstract-Conference.html)
- 官方实现：[spcl/QuaRot](https://github.com/spcl/QuaRot)
- 结构：引言，相关工作，数学背景，方法，实验验证，结论。
- 行文逻辑：背景章节只建立后续方法必需的旋转不变性与计算结构；实验严格分为准确性、真实系统性能和消融三组。
- 可借鉴点：如果论文声称零额外推理负担，应提供 checkpoint 或计算图审计；若声称实用性，则需要报告量化耗时、显存或内核性能，不能只给 PPL。

### 2.4 SpinQuant，ICLR 2025

- 正式论文：[SpinQuant: LLM Quantization with Learned Rotations](https://proceedings.iclr.cc/paper_files/paper/2025/file/e5b1c0d4866f72393c522c8a00eed4eb-Paper-Conference.pdf)
- 会议页面：[OpenReview](https://openreview.net/forum?id=ogO6DGE6FZ)
- 官方实现：[facebookresearch/SpinQuant](https://github.com/facebookresearch/SpinQuant)
- 结构：引言，动机，方法，实验，相关工作，结论。
- 行文逻辑：用大量随机旋转性能方差形成一个直接、可复现的动机现象，随后提出学习旋转来回答该现象；实验覆盖多模型、多格式、主要任务、关键机制消融和运行成本。
- 可借鉴点：动机不应是抽象口号，而应由一到两个决定性的仓库现象支撑；方法中的每一个模块都应能回指某个现象，并有对应干预实验。

### 2.5 AutoRound，直接算法基线

- 论文：[Optimize Weight Rounding via Signed Gradient Descent for the Quantization of LLMs](https://aclanthology.org/2024.findings-emnlp.662.pdf)
- 官方实现：[intel/auto-round](https://github.com/intel/auto-round)
- 定位：公开实现支持 W2A16、W3A16、W4A16 等格式，是本仓库同协议基线和实现基础之一。
- 使用原则：实验表中可以作为直接基线；相关工作与参考文献必须准确注明会议，不用“顶会 SOTA”替代具体协议说明。

## 3 对当前论文的章节设计约束

### 摘要

建议 250 至 350 个中文字，依次回答问题、核心方法、训练与部署约束、最强主结果和适用边界。不能在摘要中把只在 Qwen3-4B 完成的 HCBA 证据推广到跨模型设置。

### 引言

建议四到六个自然段。第一段给低比特 PTQ 背景与目标；第二段指出连续代理与离散部署失配；第三段指出局部块收益不可加；第四段概括统一解法；第五段给贡献。仓库开发史、失败方案清单和过多实现细节不进入引言。

### 相关工作

每个段落负责一类方法，并以“已有工作解决什么、留下什么缺口、本文处于哪个约束集合”收束。不能只罗列名称，也不能用不可比格式的公开数字暗示公平领先。

### 动机与观察

仿照 SpinQuant，保留两个决定性观察即可：无 QDQ 约束时行为目标反转；完整消费者专家退化但部分块具有正条件价值。每个观察需要对应固定变量、测量结果和方法含义。

### 方法

先给总体流程图或伪代码，再依次定义锚点、QDQ 信赖域、行为目标、候选生成和 HCBA。理论只证明约束对象与接受性质，不把标准三角不等式和验证集单调性包装为独立理论突破。

### 实验

建议顺序为：统一设置与公平性，主结果，机制干预，跨规模与跨架构，推理任务，部署与成本，位宽边界。主表必须区分 QDQ-Trust 的跨模型证据和 HCBA 的单模型证据。所有 PPL 使用 sequence length 2048；规定的六任务使用同一 lm-eval 配置。全量负结果可以进入边界小节，smoke 结果不得进入论文证据。

### 讨论、局限与结论

讨论解释方法为何在 W3 更有效及其与 on-policy 蒸馏的关系；局限明确 HCBA 的模型覆盖、顺序依赖、公开基线范围和验证集选择成本；结论只复述已经由实验支持的最窄主张。

## 4 对当前实验矩阵的直接启示

1. GPTQ、AutoRound/MSE 是当前 integer W3、相近 token 预算下最直接的公开基线。
2. OmniQuant、QuaRot、SpinQuant 具有公开实现，但它们的激活格式、旋转开销或默认位宽并不与当前 W3A16 完全一致。若无法建立同协议，应放在相关工作和资源边界表，而不是抄录不可比结果。
3. 当前稿必须加入 Qwen3-4B BF16 PPL 10.0557，明确最终 11.9894 尚未恢复到 FP，而不是只报告相对 PTQ 基线提升。
4. 当前 HCBA 选择已经有 483 秒实测耗时，应进入成本表；未知的峰值显存不能凭空补写。
5. 下一轮最有价值的新增实验不是随机种子，而是 HCBA 的跨模型完整验证、固定预算的公开 W3 基线复现，或能够检验块选择机制的有意义策略对照。
