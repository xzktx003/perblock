# DPRQ V10 论文与图表整合报告

## 实验目的

将已完成的 W3A16/G128 正式实验整理为可投稿的中文 V10 稿件，统一公开方法命名，补充相同或接近端到端平均位宽下的基线比较，并验证论文源码、参考文献和图表能够稳定生成最终 PDF。本次工作不新增 GPU 实验，不把未完成的基线写成已验证结果。

## 实验原理

V10 将方法统一表述为部署投影与风险认证量化（Deployment-Projected Risk-Certified Quantization, DPRQ）。论文以完整预算 AutoRound 为部署锚点，把候选块投影到锚点邻域，并在完整模型上下文中联合检查语言模型风险、教师决策边界与高置信预测翻转。筛选集用于发现候选块，互斥认证集用于确定最终组合；若候选不能通过认证则回退到锚点。

比较遵循端到端平均位宽口径：量化权重、未量化参数和必要元数据共同纳入统计。主表只陈述已经按本地统一协议得到的结果；VQRound、D2Quant 等近期方法保留为相关工作与待复现项。

## 实验配置

- 论文模板：仓库现有 ICLR LaTeX 模板。
- 编译工具：Tectonic 0.17.0，XeTeX/BibTeX 流程。
- 图表工具：diagram-design 规范；HTML 为可编辑源，导出 SVG 与 PDF。
- 图表字体：Noto Sans CJK SC；论文正文字体由模板控制。
- 评测模型：Qwen3-4B/8B/14B/32B 与 Llama-3.1-8B 的既有正式检查点。
- 量化格式：整数 W3A16、group size 128；平均位宽按模型实际或等价部署负载统计。
- PPL：WikiText-2，sequence length 2048。
- 准确率任务：ARC-C、ARC-E、HellaSwag、LAMBADA、PIQA、WinoGrande，采用六任务宏平均。
- 基线：GPTQModel-v7、AWQ、OmniQuant、AutoRound、TesseraQ；只在已经完成统一复现或可公平对齐的位置进入结果表。

## 实验步骤

1. 核验本地正式实验记录和平均位宽审计，移除烟雾测试与不完整运行。
2. 将内部工作名替换为公开名称 DPRQ，重写摘要、引言、相关工作、方法、实验、结论和附录。
3. 绘制方法流程图、相同部署格式结果图和候选到认证模型的跨规模迁移图。
4. 对三份 HTML 图源运行 diagram-design 自检，对 SVG 运行 XML 校验。
5. 使用 Tectonic 完整编译 `qdq_trust_v10.tex`，检查引用、交叉引用、溢出和致命错误。
6. 将 PDF 第 1、4、10、11、12、15 页栅格化并目视检查中文字体、图表、表格和页边界。
7. 运行 Git whitespace 检查与旧内部命名、过期指标扫描。

## 实验结果

- 成功生成 15 页 `qdq_trust_v10.pdf`，大小约 3.0 MiB。
- LaTeX 编译无错误、无未定义引用、无 overfull box；仅保留不影响阅读的 underfull 与插图 PDF 版本提示。
- 三张图的 HTML 自检全部返回 `OK`，SVG 均通过 `xmllint --noout`。
- 抽样页面目视检查未发现中文乱码、图表裁切、表格越界或不可读标签。
- V10 主结果如实保留边界：DPRQ 在 Qwen3-4B/14B 与 Llama-3.1-8B 上同时改善 AutoRound 的 PPL 和六任务平均；Qwen3-8B 获得更低 PPL 但准确率轻微回退；Qwen3-32B 将有害全块候选恢复到锚点邻域；Llama-3.1-8B 仍未超过 TesseraQ。
- Qwen3-4B 的 AutoRound 实际 packed 平均位宽为 4.391757 bit/parameter，算法口径为 4.370587 bit/parameter，解释了“名义 W3”不等于整模 3 bit。

## 产物

- 主稿：`qdq_trust_v10.tex`、`qdq_trust_v10.pdf`。
- 分章节：`sec/*_v10.tex`、`appendix/additional_results_v10.tex`。
- 中文全文：`papers/paper_zh_v10.md`。
- 图表：`img/dprq_overview_v10.*`、`img/dprq_results_v10.*`、`img/dprq_scaling_v10.*`。
- 位宽审计：`report/qwen3_4b_w3_effective_bitwidth_audit_20260827-200848.md`。

## 未完成项与风险

- Qwen3-14B/32B 的 OmniQuant、TesseraQ/VQRound/D2Quant 统一协议复现尚未完成。
- Llama-3.1-70B 正式扩展尚未完成。
- 当前结果不能宣称普适 W3 SOTA；论文已明确限定为相同部署格式下的风险认证与恢复能力。
- 不同公开实现的校准预算不同，后续需同时报告质量、训练 token、GPU-hours 和最终位宽。
