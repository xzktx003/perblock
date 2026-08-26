# QDQ-Trust v2 论文源文件包审计报告

## 审计目的

确认第二版论文满足仓库的版本化与目录规则，所有 LaTeX 输入和引用可解析，并且 GSM8K 与 W2 的关键数字来自机器可读实验结果，而不是手工改写错误。

## 审计原理

`audit_paper_sources.py` 从 `qdq_trust_v2.tex` 递归展开 `\input` 闭包，检查每个源文件是否存在、未转义花括号是否平衡、所有 `\cite` key 是否存在于 `references.bib`，并从 GSM8K 与 W2 JSON 重新计算两位小数的报告值，要求这些值出现在论文源文件中。它还核验论文规则要求的目录、中文 v2、ICLR style 与 bibliography 文件。

## 审计步骤

1. 递归收集 v2 主文件包含的所有章节、附录和表格。
2. 检查缺失输入与花括号平衡。
3. 对照 `references.bib` 检查引用 key。
4. 从机器结果读取 GSM8K 58.61/71.80/+13.19 与 W2 28.93/37.79，并检查论文文字与表格。
5. 检查 `reviews, sec, tab, img, code, docs, appendix, template, papers` 目录和版本文件。
6. 检测本机是否存在 LaTeX compiler。

## 审计配置

- 主文件：`qdq_trust_v2.tex`
- 中文版本：`papers/paper_zh_v2.md`
- 模板：`template/iclr2026_conference.sty` 与 `.bst`
- 审计工具：Python 标准库实现，无新增依赖
- 单元测试：`test_audit_paper_sources.py`

## 审计结果

- 论文源文件审计：通过
- 递归输入缺失：0
- 必需目录/文件缺失：0
- 未定义 citation：0
- 关键实验数字不一致：0
- 花括号不平衡文件：0
- 论文审计单元测试：3 passed
- 全部研究代码测试：74 passed
- 本机 LaTeX compiler：未安装
- PDF 编译：未执行

## 结论

v2 的 LaTeX/Markdown 源文件包完整，引用和核心结果与机器产物一致，可以作为当前论文交付版本。由于环境中没有 `latexmk`、`pdflatex`、`tectonic` 或 `xelatex`，本报告不声称 PDF 已编译；这是环境验证缺口，不是源文件完整性失败。

## 结果文件

- 审计 JSON：`code/research_propagation/results/paper_source_audit_v2_20260823-0945.json`
- 审计程序：`code/research_propagation/audit_paper_sources.py`
- 主文件：`qdq_trust_v2.tex`
- 中文论文：`papers/paper_zh_v2.md`
