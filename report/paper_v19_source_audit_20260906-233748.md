# V19 论文源文件与 Llama-3.1-8B CIRS 边界证据审计

## 实验目的

验证 `qdq_trust_v19.tex` 与 `papers/paper_zh_v19.md` 是否在保留四尺度 Qwen3 正结果的同时，完整、诚实地纳入 Llama-3.1-8B CIRS 负/边界结果，避免把认证集改善误写成跨分布或跨架构的普遍保证。

## 实验原理

审计器递归解析 LaTeX 源文件闭包，并从正式 JSON 产物生成论文必须包含的数值字面量。V19 继承 V18 的 54 项证据，新增 Llama-3.1-8B 的 PPL、六任务宏平均、实际位宽、交互计数、精确安全候选数、认证风险变化、与 AutoRound/DPRQ 的差异及 checkpoint 清理记录，共检查 69 项证据。每项证据必须同时出现在 LaTeX 和中文 Markdown 中。

## 实验配置

- 主文档：`qdq_trust_v19.tex`
- 中文稿：`papers/paper_zh_v19.md`
- Llama 结果：`code/research_propagation/results/llama31_8b_w3_cirs_finite_8x24_20260906-214518`
- 模型：Meta-Llama-3.1-8B-Instruct，32 个 Transformer 块
- 量化：整数 W3A16/G128，实际平均位宽 4.830352 bit/parameter
- 锚点/候选/对照：AutoRound / QDQ / DPRQ
- 筛选与认证：WikiText-2 validation 8+24 个互斥片段
- 搜索预算：32 个单块、496 个块对、36 个基数分层精确候选
- 测试：WikiText-2 raw test，sequence length 2048；ARC-C、ARC-E、HellaSwag、LAMBADA、PIQA、WinoGrande
- 随机性：固定单一配置，不执行种子消融

## 实验步骤

1. 在不读取测试指标的条件下完成单块/块对反事实测量、二阶集合搜索与基数分层精确校验。
2. 在互斥认证集上只裁决唯一冻结提案，并保存有限分辨率门结果。
3. 完整评测 PPL、六任务和实际 packed 位宽，确认输出拓扑与位宽不变。
4. 将 Llama 结果作为跨家族边界写入 V19 摘要、引言、主表、机制分析、局限性、结论和附录。
5. 在保留全部结构化证据后删除被 DPRQ 严格支配的最终 checkpoint。
6. 执行 V19 源文件证据审计、静态检查和回归测试。

## 实验结果

- CIRS 选择 `{0,1,2,3,7}`；496 个块对中 346 个为负 NLL 交互；36/36 个精确候选安全。
- 认证集 NLL 改善 0.010779，margin 与 flip-rate 分别改善 0.019113 和 0.002728。
- 测试结果为 8.5404 PPL、65.2424% 六任务宏平均、4.830352 bit/parameter。
- 相对 AutoRound，PPL 改善 1.6488%，宏平均提高 2.5419 个百分点。
- 相对 DPRQ，PPL 恶化 0.1906%，宏平均降低 0.5111 个百分点；结果被 DPRQ 严格支配，不进入性能前沿。
- 删除 dominated checkpoint，释放 4,866,001,161 bytes；JSON、日志和报告仍可复核，删除不可恢复。
- V19 源文件审计通过：69/69 项证据，LaTeX 与中文稿均无缺失；图、引用、标签、环境与花括号检查通过。
- 回归验证：154 项 pytest 全部通过；Ruff、两份 CIRS runner 的 Bash 语法检查与 `git diff --check` 均通过。

机器审计结果保存于 `code/research_propagation/results/paper_v19_source_audit_20260906-233748.json`。

## 结论

Llama-3.1-8B 证明 CIRS 的交互现象和相对强锚点收益可以跨家族出现，但也给出重要反例：即使唯一冻结集合在互斥认证集上同时改善三类风险，测试结果仍可能不如另一个预承诺选择器。论文因此把理论主张限定为认证流上的有限分辨率控制，把性能主张限定为四个已测 Qwen3 Pareto 扩展，不声称普适 SOTA。

## 已知限制

当前环境没有 LaTeX 编译器，未执行 PDF 编译。CIRS 尚未在更大 Llama 尺度、不同校准分布和 native W3 kernel 上验证；有限分辨率界也不是分布外泛化定理。
