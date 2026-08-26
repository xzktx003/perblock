# Llama-3.1-8B W3 有效平均位宽审计报告

时间：2026-08-26 08:55:04 CST

## 1. 审计目的

纠正仅按名义“W3”比较方法效果的不足，在相同 Llama-3.1-8B 参数集合上统一折算量化 code、group scale、zero-point、未量化参数和可选旋转参数，给出可比较的全模型有效平均位宽。该审计不运行模型推理、不做种子实验。

## 2. 位宽定义

对每个二维 Transformer 线性层 $W\in\mathbb R^{d_{out}\times d_{in}}$，group size 为 $G$，定义组数

$$
N_g=d_{out}\left\lceil\frac{d_{in}}{G}\right\rceil.
$$

全模型理论存储 bit 数为

$$
B=N_q b_w+N_g b_s+N_g b_z+N_{fp}b_{fp}+B_{rot},
$$

其中 $N_q$ 是量化矩阵参数数，$b_w=3$；$b_s=16$ 是每组 FP16 scale；对称量化理论上 $b_z=0$，非对称量化使用打包的 $b_z=3$；$N_{fp}$ 包括 embedding、lm_head、norm 等未量化参数，按 BF16 的 $b_{fp}=16$ 计；$B_{rot}$ 是无法融合的旋转参数开销。有效平均位宽为 $B/N_{all}$。

对于仓库 AutoRound/QDQ 的真实打包 checkpoint，另直接读取 safetensors 中 BF16/F16/I32 tensor 的 payload bit 数，从而包含实现实际保存的对称 `qzeros` 与打包对齐开销。

## 3. 模型参数分解

| 项目 | 数值 |
|---|---:|
| 全模型逻辑参数 | 8,030,261,248 |
| W3 量化矩阵参数 | 6,979,321,856 |
| BF16 未量化参数 | 1,050,939,392 |
| 量化参数占比 | 86.9128% |
| 量化矩阵数 | 224 |
| G128 组数 | 54,525,952 |

全模型平均位宽显著高于 3 bit，主要因为约 10.51 亿 embedding/lm_head/norm 参数仍为 BF16；因此“W3”等于“模型平均 3 bit”是不正确的。

## 4. 审计结果

| 方法/格式 | 对称性 | 理论平均 bit | 实际打包平均 bit | 理论大小 GiB | 备注 |
|---|---|---:|---:|---:|---|
| AutoRound | symmetric | 4.80998 | **4.83035** | 4.4966 | 实际格式保存 packed qzeros |
| QDQ | symmetric | 4.80998 | **4.83035** | 4.4966 | 与 AutoRound 相同部署格式 |
| Pareto 双锚投影 | symmetric | 4.80998 | **4.83035** | 4.4966 | 块选择不增加参数 |
| GPTQModel-v7 | symmetric | 4.80998 | **4.83531** | 4.4966 | 实际格式另含 g_idx/对齐开销 |
| AWQ | symmetric | **4.80998** | 未提供真实 packed checkpoint | 4.4966 | fake checkpoint 不能代表部署大小 |
| TesseraQ | asymmetric | 4.83035 | 未提供真实 packed checkpoint | 4.5156 | 每组额外 3-bit zero-point |

仓库三种真实打包模型的 payload 均为 4.5156 GiB、平均 4.83035 bit/parameter；它们虽然算法上是对称量化，但当前导出格式仍保存 `qzeros`，所以实际打包位宽与非对称 TesseraQ 的理论位宽恰好相同。

AWQ 的理论平均位宽比仓库实际 packed 模型低 0.02037 bit/parameter，差约 0.42%。TesseraQ 与仓库实际 packed 模型属于同一有效平均位宽档，不能用其非对称性解释性能差距。

LightCompress AWQ/TesseraQ 当前保存的是 BF16 fake-quant checkpoint，目录大小约 15–16 GiB，仅用于算法评测，不是部署压缩大小；因此报告使用由逻辑参数和量化格式推导的理论 packed 开销，不能把 fake checkpoint 文件大小直接填入压缩率表。

## 5. 与质量结果联合比较

| 方法 | 有效平均 bit | PPL↓ | 六任务宏平均↑ |
|---|---:|---:|---:|
| GPTQModel-v7 | 4.83531（实际） | 13.9899 | 54.5020% |
| AWQ | 4.80998（理论） | 10.4617 | 67.2529% |
| AutoRound | 4.83035（实际） | 8.6835 | 62.7005% |
| QDQ | 4.83035（实际） | 8.7282 | 66.0910% |
| Pareto 双锚投影 | 4.83035（实际） | 8.5241 | 65.7535% |
| **TesseraQ** | **4.83035（理论）** | **8.4395** | **69.8093%** |

结论非常明确：TesseraQ 在与仓库模型相同的有效平均位宽档上同时取得更低 PPL 和更高宏平均，当前方法尚未达到前沿。AWQ 位宽略低、任务平均更高但 PPL明显更差，位于另一个 Pareto 点。

## 6. QuaRot 后续审计规则

QuaRot 结果将按同一公式处理：

- 能完全融合进权重/归一化的正交变换不重复计存储；
- 随机符号向量、不可融合参数按实际 dtype 计入 $B_{rot}$；
- 在线 Hadamard 若无显式参数，存储记零，但单列推理 FLOPs/延迟，不能把“零参数”写成“零开销”；
- QuaRot→训练后的最终 checkpoint 还要做实际 packed payload 审计。

## 7. 证据位置

- 审计实现：`code/public_baselines/audit_effective_bitwidth.py`
- 单元测试：`code/public_baselines/test_audit_effective_bitwidth.py`
- 测试结果：2 passed
- 审计 JSON 目录：`code/public_baselines/results/effective_bitwidth_llama31_8b_20260826/`
- AutoRound：`autoround.json`
- QDQ：`qdq.json`
- Pareto：`pareto.json`
- GPTQModel-v7：`gptqmodel_v7.json`
- AWQ：`awq.json`
- TesseraQ：`tesseraq.json`
