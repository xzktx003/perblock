# DPRQ V11 研究品味重构与编译审计报告

## 目的

按照 `/data01/home/xuzk/workspace/ai_agent/paper_wrighting/papers/research_taste.md` 重构论文论证顺序，使文章先给出可复现、可证伪的新现象，再导出最小方法，并以真实部署预算和诚实边界组织实验；同时把新完成的 Qwen3-14B OmniQuant 正式结果写入主表。

## 写作原则

本次重构遵循五项核心要求：

1. Figure 1 优先展示独立于方法的现象，而不是复杂 pipeline。
2. 方法必须是现象的最小自然答案，避免 A+B+C 模块拼盘。
3. 明确真实资源对象：本文改善质量—存储 Pareto，不虚构未测量的 kernel 加速。
4. 在 W3 高压缩率、跨模型族和 4B—32B 规模上展示成功与失败。
5. 不隐藏 Qwen3-8B/32B 轻微回退、QuaRot 负结果和 TesseraQ 领先。

## 主要修改

- 标题从方法缩写先行改为可证伪结论：“局部重构不是部署决策”。
- 摘要改为资源墙→具体失败→关键观察→最小干预→质量/部署结果。
- 新增 Figure 1：五个完整候选双指标胜率为 0/5，32B 出现部署悬崖；同时展示 14B/32B 条件有益块的稀疏性。
- Introduction 明确核心观察跨 Qwen3 与 Llama、4B—32B 成立，并由观察直接导出“保留强锚点、只认证条件块价值”。
- Method 明确只有部署态投影和完整模型认证两个必要操作；筛选—认证只是数据隔离实现。
- Experiment 改为现象稳定性、风险信号、机制修复、质量—存储 Pareto、失败边界五个研究问题。
- 主表新增 Qwen3-14B OmniQuant：9.9267 PPL、71.3284% 宏平均、4.5027 bit/parameter。
- 资源章节新增 OmniQuant 14B 的 10.17 GPU-hours，明确历史方法 GPU-hours 尚未全部统一记录。
- 讨论与结论删除“Qwen3-14B OmniQuant 待补”旧表述；剩余缺口限定为 14B TesseraQ、32B OmniQuant/TesseraQ、VQRound/D²Quant 和 Llama-3.1-70B。

## 产物

- LaTeX 主稿：`qdq_trust_v11.tex`
- 分章节：`sec/*_v11.tex`
- 附录：`appendix/additional_results_v11.tex`
- 中文全文：`papers/paper_zh_v11.md`
- 现象图源：`img/dprq_failure_phenomenon_v11.html`
- 现象图导出：`img/dprq_failure_phenomenon_v11.svg`、`img/dprq_failure_phenomenon_v11.pdf`
- 编译 PDF：`qdq_trust_v11.pdf`

## 验证

- Tectonic 0.17.0 完整编译成功，输出 16 页 PDF。
- 无 LaTeX 错误、未定义引用、citation/reference warning 或 overfull box。
- Figure 1 HTML 通过 diagram-design self-check，SVG 通过 XML 校验。
- 目视检查第 1、2、5、10、12、16 页：中文字体、Figure 1、方法图、结果图、表格和附录均无乱码、裁切或越界。
- `git diff --check` 通过。

## 剩余风险

- 当前 Figure 1 证明的是“逐块优化形成的完整候选不能安全累加”，尚未给出每个块局部 MSE 与最终风险的逐点相关系数；若投稿前补做该诊断，可进一步强化 signal-level 机制证据。
- 未完成真实低比特 kernel 的显存、prefill/decode 吞吐和延迟测量，因此不能声称真实速度 SOTA。
- 尚未完成所有近期强基线与模型的笛卡尔积，论文继续明确限制主张范围。
