# V14 中文论文与 LaTeX 源文件审计报告

时间：2026-09-01 01:10:44 CST

## 1. 审计目的

验证 V14 是否满足仓库论文结构要求、`research_taste.md` 的现象优先写作原则、机器实验结果一致性和基本 LaTeX 源文件完整性；明确当前能够证明的完成项与仍未覆盖的投稿门禁。

## 2. 写作原则

V14 不再把仓库内部模块名称当作叙事主线，而采用以下公开论证链：

1. 可复现现象：五个模型的逐块优化完整候选双指标胜率为 0/5，但条件有益块稀疏存在；
2. 排除替代解释：固定离散码后将局部部署 SSE 降低 95.92%，PPL 仍基本不变；
3. 最小方法：部署权重位移约束与完整模型三目标条件认证；
4. 真实 Pareto：按实际平均位宽比较完整预算 GPTQ、OmniQuant、AutoRound、DPRQ、TesseraQ；
5. 诚实边界：保留 8B/32B 回退、TesseraQ/OmniQuant 的优势、QuaRot 负结果、70B 和 kernel 未完成项。

固定码 scale 投影被定位为部署正确性步骤与机制反证，不再包装为主要质量创新。这一取舍直接来自 Qwen3-14B 严格固定码配对实验。

## 3. 文件结构

已生成：

- 中文完整稿：`papers/paper_zh_v14.md`；
- 主文件：`qdq_trust_v14.tex`；
- 分章：`sec/abstract_v14.tex`、`introduction_v14.tex`、`related_work_v14.tex`、`method_v14.tex`、`experiment_v14.tex`、`conclusion_v14.tex`；
- 附录：`appendix/additional_results_v14.tex`；
- 新图：两份可编辑 HTML、独立 SVG 和 LaTeX 可嵌入 PDF。

中文稿包含摘要、关键词、引言、相关工作、方法、实验设置、实验结果、局限性、结论和参考文献。

## 4. 静态审计步骤与结果

| 检查 | 结果 |
|---|---|
| LaTeX `input` 递归闭包 | 通过，9 个源文件 |
| 花括号平衡 | 通过 |
| begin/end 环境配对 | 通过 |
| 引用键 | 14 个引用键全部存在于 `references.bib` |
| label/ref | 20 个 label，无重复或缺失引用 |
| 图片依赖 | 5 个 `includegraphics` 文件全部存在 |
| Markdown 必需章节 | 全部存在 |
| 关键结果字面值 | 通过 |
| 机器 JSON 一致性 | Qwen3-4B/8B GPTQ 与 4B/8B/14B/32B TesseraQ 的 PPL、宏平均、实际位宽均匹配 |
| 固定码配对证据 | SSE、PPL、宏平均与正式 JSON 匹配 |
| 图形 HTML 自检 | 两图均通过 |
| SVG XML | 两图均可解析 |
| PDF 图形 | 各 1 页，可提取英文标题与图中文字 |
| 打包与位宽审计单元测试 | 通过，`7 passed`；运行时显式使用仓库 `code/` 作为 `PYTHONPATH` |
| `git diff --check` | 通过 |

## 5. 图形内容

- Figure 1 使用已有五模型候选失败图，满足“先现象、后方法”；
- 方法图解释参考模型、候选块和完整模型认证；
- 部署网格图展示四规模约 96% 数值闭合，但图注明确其不保证质量；
- Qwen3 Pareto 图按四个局部坐标展示前沿随规模变化；
- 候选—认证迁移图展示 32B 部署悬崖与恢复。

服务器缺少 CJK 图形字体，因此两张新图采用英文图内文字，中文正文提供图注。这样无需增加字体依赖，PDF 图可以稳定嵌入。

## 6. 未完成门禁

当前环境没有 `latexmk`、`pdflatex`、`xelatex` 或 `tectonic`，因此无法声称整篇 V14 已成功编译。现有静态审计不能替代最终 PDF 的分页、浮动体位置、表格宽度和中文字体检查。

从论文证据看，Llama-3.1-70B、真实 W3 kernel 测速，以及 VQRound/D²Quant 的统一复现仍未完成。V14 已达到结构完整、论证诚实、数据一致的“投稿形态源稿”，但还不能据此宣称完成全部 ICLR 投稿门禁或普适 SOTA。
