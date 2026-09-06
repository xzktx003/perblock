# V17 论文源文件与 packed 证据审计报告

## 1. 审计目的

验证 V17 的 LaTeX 分文件、中文完整稿、图表引用与核心数值是否闭合，并重点确认 Qwen3-4B/8B DPRQ 的“实际平均位宽”来自真实 packed checkpoint，而不是从锚点或 fake-quant 口径推断。

## 2. 审计原理

审计器递归解析 `qdq_trust_v17.tex` 的 `input` 闭包，检查花括号、环境、标签、交叉引用、BibTeX key 和图片路径；再从正式 CIRS、DPRQ、SliderQuant、D²Quant 以及新增 DPRQ packed 审计 JSON 中解析 39 个证据字面量，要求其同时出现在 LaTeX 与 `papers/paper_zh_v17.md` 中。

## 3. 审计配置

| 项目 | 配置 |
|---|---|
| 主文件 | `qdq_trust_v17.tex` |
| 中文完整稿 | `papers/paper_zh_v17.md` |
| 源文件闭包 | 主文件加 8 个 section/appendix，共 9 个文件 |
| 新增位宽证据 | 4B DPRQ 4.391757 bit；8B DPRQ 5.101838 bit |
| 新增重载证据 | 4B PPL 11.6873；8B PPL 11.1429；六任务逐项与旧口径一致 |
| 审计工具 | `code/research_propagation/audit_paper_sources.py` |
| 机器输出 | `code/research_propagation/results/paper_v17_source_audit_20260906-123340.json` |
| LaTeX 编译器 | 当前环境未安装 |

## 4. 审计步骤

1. 递归收集 V17 全部 LaTeX 输入并检查结构闭合。
2. 核验论文规则要求的目录、中文稿章节、图片与参考文献。
3. 从机器 JSON 解析 39 个结果字面量，在 LaTeX 和中文稿中双向匹配。
4. 单独核对 4B/8B DPRQ 的 packed 位宽、PPL 与六任务重载闭合。
5. 运行研究代码测试、Ruff、Shell 语法和 `git diff --check`。

## 5. 审计结果

- 论文源文件审计通过，39/39 个机器证据字面量闭合。
- 缺失源文件、章节、图片、BibTeX key、标签和引用均为 0。
- 重复标签、环境不配对、花括号不平衡均为 0。
- 4B/8B DPRQ 的实际平均位宽均与同规模匹配 W3 参考逐值相等，绝对差为 0。
- 两个 packed checkpoint 重载后的 PPL 和六任务分数均与旧 fake-quant 评测逐值一致。
- 仓库研究测试范围共 157 项通过，6 条既有依赖 warning；定向 Ruff、四个运行脚本的 `bash -n` 与 `git diff --check` 均通过。
- 四份旧 fake 条件 checkpoint 在全部质量与位宽门禁通过后删除，共释放 14,909,595,201 bytes（13.885 GiB）；冻结选择与真实 packed checkpoint 保留。

## 6. 结论与边界

V17 当前关于 4B/8B DPRQ“实际 packed 位宽”的表述已有直接物理 payload 证据，CIRS 的 4B/8B/14B Pareto 结论没有因复现而改变。当前未完成项仍是 32B 与 Llama 模型族的 CIRS 外推，以及 native W3 kernel 的延迟/吞吐验证。由于本机无 LaTeX 编译器，PDF 编译与最终排版仍未验证。
