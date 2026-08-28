# DPRQ 中文论文 V12 更新报告

## 更新目的

将 Qwen3-32B OmniQuant 正式复现结果纳入完整中文论文，按 `research_taste.md` 的指导维持“现象先行、方法是最小自然推论、资源与失败边界诚实披露”的论证结构。此次更新尤其避免把 DPRQ 写成它并未达到的普适 W3 SOTA。

## 写作原则

1. 核心现象仍是跨五个模型的“局部优化—部署行为错位”，而不是从方法模块倒推问题。
2. 新基线必须按相同端到端平均位宽比较，不能用名义 W3 掩盖 embedding、head、scale 与 zero-point 的成本。
3. PPL 与任务宏平均分开报告；互不支配时写成 Pareto 取舍，不选一个指标包装全面胜出。
4. 明确披露单 GPU-hours、校准预算、fake checkpoint 清理与未完成强基线。
5. 负结果进入摘要、主表、讨论和局限性，而不是只放附录。

## 主要改动

- 新增 Qwen3-32B OmniQuant 主表结果：3.7590 bit/parameter、PPL 8.2222、六任务 73.4863%。
- 将 Qwen3-32B 分组的最优 PPL 标为 OmniQuant、最优宏平均标为 AutoRound。
- 摘要明确：OmniQuant 相对 DPRQ 的 PPL 低 4.08%，但宏平均低 0.20 个百分点，两者互不支配。
- 结果讨论不再声称 DPRQ 在 32B 超过 OmniQuant；方法贡献收缩为传播风险控制与条件块价值认证。
- 资源节新增 32B OmniQuant 量化/保存 20.26 GPU-hours，以及约 0.79 小时统一评测。
- 附录新增 32B OmniQuant 的六任务明细、平均位宽、运行时与 checkpoint 清理记录。
- 删除“Qwen3-32B OmniQuant 待补”的过时条目；当前未完成项为 14B/32B TesseraQ、VQRound、D²Quant 和 Llama-3.1-70B。

## 文件

- LaTeX 主文件：`qdq_trust_v12.tex`
- 分节：`sec/abstract_v12.tex`、`sec/introduction_v12.tex`、`sec/related_work_v12.tex`、`sec/method_v12.tex`、`sec/experiment_v12.tex`、`sec/conclusion_v12.tex`
- 附录：`appendix/additional_results_v12.tex`
- 中文 Markdown：`papers/paper_zh_v12.md`
- 编译 PDF：`qdq_trust_v12.pdf`
- 核心现象矢量图：`img/dprq_failure_phenomenon_v12.svg/.pdf`，并保留 HTML 源文件

## 验证结果

- Tectonic 编译成功，PDF 共 16 页。
- 无 LaTeX error、undefined reference/citation 或 overfull box；仅有不影响版面的 underfull 与输入 PDF 版本提示。
- 16 页全部渲染为联系表检查，主结果表所在第 9 页进一步按原始分辨率检查，无裁切、乱码或列溢出。
- SVG 通过 `xmllint --noout`。
- 有效平均位宽审计测试：2 passed。
- `git diff --check` 通过。

## 当前证据边界

V12 仍不是投稿终稿。DPRQ 在 Qwen3-4B/8B/14B 上超过已复现 OmniQuant，但在 Qwen3-32B 上不支配 OmniQuant，在 Llama-3.1-8B 上也未超过 TesseraQ。下一轮需要继续补齐 Qwen3-14B/32B TesseraQ 或其他兼容强候选，Llama-3.1-70B 仍按约定最后执行。全文没有声称真实 kernel 吞吐提升，因为尚未完成对应测量。
