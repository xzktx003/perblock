# V15 中文论文、研究品味与源文件审计报告

时间：2026-09-05 14:35:00 CST

## 1. 审计目的

验证 V15 是否落实 `research_taste.md` 的论文写作要求，并检查论文结构、机器实验结果、同位宽比较口径、图形资产和 LaTeX/Markdown 源文件之间的一致性。本报告同时区分“已经由实验支持的结论”与“尚不能宣称的结论”，避免将工程性闭环包装成普适 SOTA。

## 2. 写作原则与论文主线

V15 按照“新现象 → 机制排除 → 最小干预 → 真实 Pareto → 诚实失败边界”的论证链重写：

1. **新现象。** 在 Llama 3 70B、W3/G128 的相近实际平均位宽下，AutoRound 将第 0 层局部重构损失从 0.000512 降到 0.000001，但完整模型 WikiText-2 PPL 达到 6201.4066；同链路 RTN 为 9.2621，GPTQ 为 7.5619。这说明更好的局部代理目标可能对应更差的部署动作。
2. **排除替代解释。** 通过真实形状 pack/dequant 奇偶校验、同链路 RTN、未经仓库修改的 AutoRound API 以及 Qwen3-14B 固定离散码对照，分别排除明显的打包错误、统一评测链路失效、仓库 hook 特有错误和单纯连续参数拟合不足。
3. **最小方法干预。** 保留强 PTQ 锚点，只把逐块候选视为待认证动作；候选必须同时通过验证 NLL、锚点决策边界和高置信 top-1 翻转约束，才允许写回完整模型。参考模型可以是 FP 教师，也可以是冻结的强量化锚点，但二者保护的对象不同，正文已明确区分。
4. **真实 Pareto。** Qwen3-4B/8B/14B/32B 与 Llama-3.1-8B 的主表按实际/等效平均位宽比较 GPTQ、OmniQuant、AutoRound、DPRQ 和 TesseraQ，而不是只比较名义 W3。
5. **诚实失败边界。** 70B 上 45/80 个块改善局部验证 NLL，但 0/80 通过全部风险门，最终空集回退并严格恢复 GPTQ 的 PPL、六任务宏平均和位宽。该结果支持“认证能拒绝危险更新”，不支持“70B 上超过 GPTQ”或“普适 SOTA”。

论文的中心贡献因此不是模块堆叠，也不是 CLIP 系数或 scale 的经验调参，而是一个可证伪的部署风险现象、对替代解释的实验排除，以及在强锚点之上的最小条件风险认证规则。

## 3. 实验配置与关键证据

- 模型：官方 Meta Llama 3 70B（80 层，约 70.55B 参数）；不得写作 Llama-3.1-70B。
- 量化：权重 W3、group size 128；以 packed average bits 作为公平比较口径。
- 校准与筛选：128 条、序列长度 2048、200 步候选优化；80 个块逐块筛选。
- PPL：WikiText-2，序列长度 2048。
- 准确率：ARC-C、ARC-E、HellaSwag、LAMBADA、PIQA、WinoGrande 的宏平均。
- 正式认证结果：PPL 7.5618847，六任务宏平均 63.2895%，实际平均位宽 3.534268 bit/param。
- 强 GPTQ 锚点：与正式认证结果完全一致；算法平均位宽 3.508705 bit/param，实际打包平均位宽 3.534268 bit/param。
- 投影候选：PPL 169.2125，因 PPL 大于 100 的质量门限跳过六任务评测。
- 带审计 hook 的 AutoRound 200 步复现：PPL 7213.1104；未经修改的原生 API 对照为 6201.4066。
- 认证筛选：45/80 个块的验证 NLL 改善不小于 `1e-5`，0/80 个块同时满足全部风险约束；最终写回 0 个张量并执行空集回退。

正式 70B 实验使用单张 GPU 顺序运行，没有并发量化实验。中间 GPTQ 重建锚点与完整候选 checkpoint 在最终 PPL、六任务准确率和位宽门禁通过后删除，共释放约 58.09 GiB；最终认证模型保留。

## 4. 论文与图形文件

论文源文件包括：

- 中文完整稿：`papers/paper_zh_v15.md`；
- LaTeX 主文件：`qdq_trust_v15.tex`；
- 分章：`sec/abstract_v15.tex`、`sec/introduction_v15.tex`、`sec/related_work_v15.tex`、`sec/method_v15.tex`、`sec/experiment_v15.tex`、`sec/conclusion_v15.tex`；
- 附录：`appendix/additional_results_v15.tex`。

V15 新增或版本化的核心图形为：

- `img/figure1_llama70b_proxy_failure_v15.{svg,pdf}`：70B 局部代理失效现象与 80 块认证筛选；
- `img/dprq_overview_v15.{html,svg,pdf}`：强 PTQ 锚点、候选动作和完整模型认证方法图；
- `img/figure1_deployment_grid_mismatch_v15.{html,svg,pdf}`：部署网格不匹配；
- `img/figure2_qwen3_pareto_v15.{html,svg,pdf}`：Qwen3 同位宽 Pareto。

图 1 首先展示反常现象，而不是把方法流水线放在第一张图；方法图随后解释最小干预，这与 `research_taste.md` 的叙事顺序一致。70B 图由 `code/figures/generate_v15_llama70b_figure.py` 和精确导出的 `code/figures/data/llama3_70b_screen_v15.csv` 生成。

## 5. 审计步骤与结果

| 检查 | 结果 |
|---|---|
| V15 LaTeX `input` 递归闭包 | 通过，共 9 个源文件 |
| 花括号与 `begin/end` 环境配对 | 通过 |
| 引用键 | 无缺失 |
| `label/ref` | 无重复标签或缺失引用 |
| LaTeX 图片依赖 | 6 个图形文件全部存在 |
| Markdown 必需章节与图片 | 全部存在 |
| 70B 关键结果字面值 | 与正式 JSON 一致 |
| 70B 筛选 CSV | 80 行与 `screen.json` 精确一致 |
| SVG | 4 份 V15 SVG 均可解析为 XML |
| PDF 图形 | 4 份 V15 PDF 均为单页且可提取文本 |
| Python 语法检查 | 通过 |
| 单元测试 | `117 passed`，5 个既有 warning |
| `git diff --check` | 通过 |

机器审计文件：`code/research_propagation/results/paper_source_audit_v15_20260905-142500.json`，结果为 `passed: true`。

## 6. 未完成门禁与剩余风险

1. 当前环境的 `PATH` 中没有 `latexmk`、`pdflatex`、`xelatex` 或 `tectonic`，因此尚不能声称整篇 V15 PDF 已成功编译；静态审计不能替代分页、浮动体、表格宽度和中文字体的最终视觉检查。
2. 70B 认证结果等于 GPTQ，不优于 GPTQ；它是安全边界证据，不是 70B SOTA 证据。
3. AutoRound 机制审计基于本地 0.12.0 实现，不能外推到未来版本、其他模型或其他位宽。
4. VQRound、D²Quant 等近期方法尚未在统一的本地 packed-bit 评测链中完整复现。
5. 当前没有原生 W3 推理 kernel 的端到端时延/吞吐证据，故论文只能报告质量—位宽 Pareto，不能宣称硬件速度 SOTA。

结论：V15 已形成符合 `research_taste.md` 的完整中文稿和结构化 LaTeX 源稿，关键数字均有机器证据，且对 70B 的失败边界表述诚实；但在完成整篇 PDF 编译、近期强基线统一复现和原生 W3 系统评测之前，仍不应宣称已满足全部 ICLR 投稿门禁。
