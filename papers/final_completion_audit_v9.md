# QDQ-Trust 论文迭代目标完成性审计

日期：2026-08-25

审计对象：中文论文 V1 至 V9、ICLR 风格审稿、实验报告、公开基线原始结果、LaTeX 投稿源文件与版本台账。

## 用户要求逐项核验

| 编号 | 要求 | 权威证据 | 结论 |
|---:|---|---|---|
| 1 | 中文论文，内容按 ICLR/ICML/AAAI/NeurIPS 方法论文标准组织 | `papers/paper_zh_v9.md` 包含摘要、引言、相关工作、问题定义、方法、实验、讨论、局限、结论与参考文献；`reviews/top_conference_writing_reference_20260824.md` 给出 GPTQ、OmniQuant、QuaRot、SpinQuant 的章节组织参照 | 已满足 |
| 2 | 论文存入 `papers/`，每轮递增版本 | `papers/paper_zh_v1.md` 至 `papers/paper_zh_v9.md` 均存在且非空 | 已满足 |
| 3 | 参考已发表顶会论文的行文与实验组织 | 顶会写作参照记录正式论文、会议页面、公开实现、章节职责和本稿约束；V9 相关工作与参考文献覆盖 ICLR、NeurIPS、MLSys 与 EMNLP 基线 | 已满足 |
| 4 | 论文实验不得使用 smoke，PPL 与任务采用完整评测 | OmniQuant PPL 覆盖 WikiText-2 raw test 的 146 个 2048 窗口、298,862 token；六任务 JSON 标记 `completed_tasks=6` 和 `complete=true`；GSM8K 使用完整 1,319 题；论文不引用 smoke 数值 | 已满足 |
| 5 | 实验同时只占一张 GPU | 公开基线 `run_manifest.json` 记录 `visible_gpu_count=1`、`torch_cuda_device_count=1`、`nproc_per_node=1`；W2、Bi-HCBA、Qwen3-8B 等正式报告均记录单卡顺序执行 | 已满足 |
| 6 | 每个版本完成后进行 ICLR 视角审稿 | V2、V4 至 V9 有当轮审稿文件；V1、V3 已补做并明确标注回顾性审稿，未伪装成同日评审 | 已满足 |
| 7 | 根据审稿问题继续修改或补实验 | `papers/version_review_log.md` 逐轮记录 V1 到 V9 的问题、修改和下一轮动作；Bi-HCBA、跨模型结果和公开 OmniQuant 复现均可追溯到前轮审稿缺口 | 已满足 |
| 8 | 长实验期间静默，不频繁轮询 | 公开基线量化由单一前台终端等待返回；manifest 记录完整 9,825.61 秒运行。失败与重试均保留独立结果目录 | 已满足 |
| 9 | 建立版本表，记录审稿意见、修改与分维度评分 | `papers/version_review_log.md` 覆盖 V1 至 V9，并记录行文、创新、实验、理论与总体评分 | 已满足 |
| 10 | 优先比较有公开代码的方法，消融应检验方法机制，不做种子消融 | 主公开基线来自固定提交的 ModelTC/LightCompress；消融覆盖移除 QDQ、独立合并、前后向顺序与条件改善符号翻转；未进行随机种子消融 | 已满足 |
| 11 | 持续迭代至达到 ICLR 投稿标准 | V9 独立审稿给出 7/10，判断为达到实证型方法论文投稿门槛；公开强基线、三模型、机制干预、生成任务、负结果与部署审计形成完整证据链 | 已满足 |

## 项目结构规则核验

| 规则 | 证据 | 结论 |
|---|---|---|
| 实验代码与结果位于 `code/` | 公开基线 runner、配置、补丁、manifest、PPL 和六任务 JSON 位于 `code/public_baselines/` | 已满足 |
| 实验报告位于 `report/` 且包含目的、原理、步骤、结果和配置 | `report/public_omniquant_qwen3_4b_w3_full_20260825-121902.md` 含对应完整章节 | 已满足 |
| 六项准确率任务符合仓库规定 | ARC-C、ARC-E、HellaSwag、LAMBADA、PIQA、WinoGrande 全部完成 | 已满足 |
| PPL sequence length 为 2048 | PPL 原始 JSON 记录 `seqlen=2048` | 已满足 |
| 论文使用 LaTeX 模板并分章节 | `qdq_trust_v9.tex` 使用 `template/iclr2026_conference`；正文拆分为 `sec/*_v9.tex`，附录位于 `appendix/additional_results_v9.tex` | 已满足 |
| 必需目录存在 | `reviews`、`sec`、`tab`、`img`、`code`、`docs`、`appendix`、`template`、`papers`、`report` 均存在 | 已满足 |

## 最终论文证据边界

V9 支持的最强结论是：在 Qwen3-4B-Instruct-2507 的整数 W3A16/G128 设置下，QDQ-Trust 使用 8,192 个校准 token，取得 12.2790 WikiText-2 PPL 和 64.28% 六任务宏平均；公开 Qwen3 兼容 LightCompress OmniQuant 使用非对称 W3、262,144 个校准 token 和 20 epochs，对应结果为 12.3398 与 63.49%。QDQ-Trust 在 Qwen3-8B 和 Meta-Llama-3-8B 上也同时改善各自锚点。Bi-HCBA 在三个模型上降低 WikiText-2 PPL，但只在 Qwen3-4B 上提高六任务宏平均。

论文没有声称跨格式、跨位宽或全参数 QAT 的广义 SOTA，也没有把 selection NLL 单调性扩写成任务泛化保证。W4 混合、W2 失败、Meta-Llama 弱锚点和 fake-dequantized OmniQuant 输出差异均进入主文或附录。

## 验证缺口

当前机器没有 XeLaTeX、LuaLaTeX、pdfLaTeX、latexmk、tectonic 或 chktex，Docker daemon 也不可访问。LaTeX 源文件已通过输入文件、花括号、主要环境、11 个 BibTeX 引用键和禁用措辞的静态审计，但没有生成 PDF，因此表格浮动位置、中文字体和最终页宽仍属于投稿打包阶段的工程检查。该缺口不改变论文内容与实验目标的完成结论，也不能被表述为“PDF 已成功编译”。

## 最终判断

V9 已满足用户定义的论文迭代目标，并达到当前证据支持的 ICLR 实证型方法论文投稿门槛。评分是审稿判断，不是录取保证。若后续继续研究，Qwen3-8B 的公开 OmniQuant 复现和固定预测的 paired bootstrap 是增量增强项，不是当前主张成立的前置条件。
