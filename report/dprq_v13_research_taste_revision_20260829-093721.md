# DPRQ V13 论文写作品味审计与修订报告

## 1. 审计目的

本次审计以 `/data01/home/xuzk/workspace/ai_agent/paper_wrighting/papers/research_taste.md` 为硬约束，检查 V13 是否形成“新现象—机制闭环—最小方法—真实 Pareto—证据边界”的完整论证，而不是把多个量化模块拼接后包装成新方法。

## 2. 审计原则与论文落点

| `research_taste.md` 原则 | V13 落点 | 审计结论 |
|---|---|---|
| 先发现现象，再设计方法 | Figure 1 首先展示五个模型完整候选双指标胜率 0/5，以及 14B/32B 只有极少数条件有益块 | 满足；现象独立于 DPRQ 方法描述且可证伪 |
| 非均匀性是创新来源 | 候选块的部署价值稀疏、依赖已接受集合、沿深度非加性 | 满足；创新对象是条件块价值而非新损失名称 |
| 方法是观察的最小自然推论 | 只保留部署态投影与完整模型风险认证；筛选—认证只是数据隔离实现 | 满足；没有引入恢复网络或无关训练模块 |
| 压缩对象对应真实资源墙 | 明确对象为模型存储与权重带宽，最终为单一 packed W3；不声称未测量的 kernel 加速 | 满足 |
| 高压缩率是试金石 | 主赛道固定 W3A16/G128，并审计端到端有效平均位宽 | 满足 |
| 系统实现是方法的一部分 | 区分 packed 实际位宽与 fake-dequantized 等价位宽，披露 scale、zero-point 与对齐成本 | 满足，但真实吞吐仍是未完成项 |
| 诚实展示边界 | 显式保留 Qwen3-8B/32B 轻微测试回退、Qwen3-14B/Llama-8B TesseraQ 领先、32B OmniQuant Pareto 点和 QuaRot 负结果 | 满足 |

## 3. 本次文字修订

1. 将摘要中的“更高预算 TesseraQ”收窄为“每块更新次数更高的 TesseraQ”，避免把更新步数、GPU-hours 和最终部署成本混成同一类预算。
2. 在实验设置中补全 Qwen3-14B TesseraQ 的真实协议：C4 `256×2048`、每块 2500 次更新；同时明确 Llama-3.1-8B TesseraQ 使用 WikiText-2，而不是暗示两者校准语料相同。
3. 将“AutoRound 与候选生成”改为“AutoRound 与部署投影候选”，避免读者误以为所有公开候选生成器都使用 Pile 与每块 200 次更新。
4. 相关工作同步承认 TesseraQ 在 Qwen3-14B 与 Llama-3.1-8B 两个设置均双指标领先 DPRQ。
5. LaTeX 分节稿与 `papers/paper_zh_v13.md` 保持同义同步。

## 4. 版本的可守主张

- 现象主张：局部逐块优化的改善不能直接作为部署写入判据；五个模型上的完整候选均未同时优于完整预算 AutoRound，但少量块仍有条件正价值。
- 方法主张：DPRQ 在同格式候选之间做部署态位移控制与完整模型三风险认证，并提供空集回退；它是候选组合与风险控制框架，不冒充新的底层量化器。
- 效果主张：DPRQ 在部分模型改善 AutoRound，并在已完成的 Qwen3-4B/8B/14B 上超过同位宽 OmniQuant；不声称普遍 W3 SOTA。
- 系统主张：当前证据支持相同或接近平均位宽下的质量—存储 Pareto，不支持未经测量的端到端加速结论。

## 5. 仍需补强的证据

1. 在 TesseraQ 级强候选/锚点上验证风险认证能否产生额外 Pareto 改善；必须先解决 packed 与 fake-dequantized 模块拓扑和对称/非对称格式兼容，不能直接混块。
2. 完成 Qwen3-32B TesseraQ、VQRound 或 D²Quant 的统一协议对照。
3. Llama-3.1-70B 最后执行，并继续报告有效平均位宽与资源消耗。
4. 若要声称系统加速，补充真实低比特 kernel 的显存、prefill/decode 吞吐与延迟；在此之前只报告理论存储负载。

## 6. 审计配置

- 论文版本：`qdq_trust_v13.tex`
- 中文稿：`papers/paper_zh_v13.md`
- 版式：ICLR 2026 conference template，中文 `ctex`
- 核心模型：Qwen3-4B/8B/14B/32B，Llama-3.1-8B
- 位宽：整数 W3A16/G128；主表报告实际或逻辑等价平均 bit/parameter
- PPL：WikiText-2 raw test，sequence length 2048
- 准确率工具与任务：lm-eval；ARC-C、ARC-E、HellaSwag、LAMBADA、PIQA、WinoGrande
- 写作指导：`research_taste.md`

## 7. 风险结论

V13 的论文故事已经从“局部工程调优”收敛为“局部代理与完整部署行为错位”的机制论文，符合现象优先和最小干预原则。当前最大风险不在文字，而在证据上界：TesseraQ 已证明候选生成器能超过原 DPRQ，因此下一版不能继续只优化叙事，必须验证强候选与认证框架能否合法组合并产生实际收益。

## 8. 验证结果

- 使用本机 Tectonic 重新编译 `qdq_trust_v13.tex`，生成 16 页 `qdq_trust_v13.pdf`；编译无未定义引用或致命错误，仅有 PDF 版本与 underfull box 非阻塞警告。
- PDF 文本检查确认标题、C4、2500 次更新、TesseraQ、W3 与 SOTA 边界表述均进入成品。
- 原尺寸检查第 9 页主结果表：表格未裁切，Qwen3-14B TesseraQ、Qwen3-32B OmniQuant/AutoRound Pareto 与位宽口径可读。
- 原尺寸检查第 16 页附录：Qwen3-14B TesseraQ 的 C4 `256×2048`、10 阶段×250 次更新、兼容补丁与正式结果完整可读。
- `bash -n` 通过 Qwen3-14B TesseraQ 运行脚本；YAML 配置可解析。
- LightCompress Qwen3 兼容补丁可在已运行源码上干净反向校验，证明工作树中的补丁内容与实际应用一致。
- Figure 1 SVG 通过 `xmllint`；`test_audit_effective_bitwidth.py` 共 2 项测试全部通过；除标准 unified patch 必需的 4 个空白上下文前缀外，其余已暂存文件均通过行尾差异检查。
