# V17 论文源文件证据审计报告

## 1. 审计目的

验证 V17 中文论文的 LaTeX 分文件、中文 Markdown 完整稿、图表引用和核心数值主张是否与机器可读实验产物一致，并检查仓库规定的论文结构是否齐全。

## 2. 审计原理

审计器递归解析 `qdq_trust_v17.tex` 的 `input` 闭包，核对括号、环境、标签、交叉引用、BibTeX key 与图片路径；再从正式 CIRS、DPRQ、SliderQuant 和 D²Quant JSON 中解析核心证据字面量，要求这些数值同时出现在 LaTeX 源文件闭包与 `papers/paper_zh_v17.md` 中。该检查验证来源一致性，不替代同行评审或 PDF 视觉检查。此报告已由后续包含 4B/8B DPRQ packed 审计的新时间戳报告取代。

## 3. 审计配置

| 项目 | 配置 |
|---|---|
| 主文件 | `qdq_trust_v17.tex` |
| 中文完整稿 | `papers/paper_zh_v17.md` |
| 分文件数 | 8 个 section/appendix 输入；连同主文件共 9 个源文件 |
| 机器证据 | Qwen3-4B/8B/14B CIRS、Llama 3 70B DPRQ、SliderQuant、D²Quant |
| 证据字面量 | 35 个 |
| 图形 | 条件价值、70B 失效、跨模型恢复、CIRS 流程、Qwen3 Pareto 等 |
| 审计工具 | `code/research_propagation/audit_paper_sources.py` |
| LaTeX 编译器 | 当前环境未安装 |

## 4. 审计步骤

1. 递归收集主文件与所有 `input` 源文件。
2. 检查必需目录、中文稿章节、LaTeX 环境和引用闭合。
3. 从 JSON 解析 35 个正式结果字面量，并在 LaTeX 与 Markdown 中逐项匹配。
4. 检查所有 LaTeX 与 Markdown 图片是否存在。
5. 运行研究代码测试、定向 Ruff、Shell 语法与 `git diff --check`。

## 5. 审计结果

- 论文源文件审计：通过。
- 源文件闭包：9 个文件。
- 机器证据字面量：35/35 同时出现在 LaTeX 与 Markdown。
- 缺失章节、文件、图片、BibTeX key、标签引用：0。
- 重复标签、环境不配对、花括号不平衡：0。
- 研究代码测试：129 项通过。
- 本次改动文件 Ruff、三个运行脚本 `bash -n`、`git diff --check`：通过。

## 6. 结论与边界

V17 已满足仓库结构和机器证据闭合要求，且主张明确收缩为“4B/8B/14B 同位宽已测 Pareto 前沿扩展”，没有声称普适双指标 SOTA。当前唯一未完成的发布级验证是 LaTeX PDF 编译与排版检查，因为环境中没有 `latexmk`、`pdflatex`、`tectonic` 或 `xelatex`。提交前仍需在具备 TeX 环境的机器上完成该步骤。
