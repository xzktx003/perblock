# 论文版本审稿与修改台账

更新时间：2026-08-25

## 版本总表

| 版本 | 日期 | 核心内容与证据 | 行文 | 创新 | 实验 | 理论 | ICLR 总评 | 主要审稿问题 | 下一版落实的修改 | 状态 |
|---|---|---|---:|---:|---:|---:|---:|---|---|---|
| V1 | 2026-08-23 | 首次提出 post-QDQ 信赖域；Qwen3-4B/8B 与 Llama W3 初步结果 | 4.5 | 6.0 | 4.5 | 5.0 | 4/10 | 篇幅过短；缺完整 GSM8K、W2 公平预算、机制与边界；方法和结果像扩展摘要 | V2 补充 GSM8K、W2 全预算、因果组件和跨架构因子实验 | 已完成，回顾性评分 |
| V2 | 2026-08-23 | 完整 QDQ-Trust 证据；GSM8K、W2 失败、packed 审计和 2×2 因子实验 | 6.5 | 6.5 | 6.5 | 5.5 | 6/10 | 理论较基础；强公开基线有限；缺 FP generation；中文稿仍较简略 | V3 扩写动机、方法推导、实验设置、讨论和局限 | 已完成，已有正式就绪性审计 |
| V3 | 2026-08-23 | 形成完整中文长稿；系统整理 LOQ、Band-RKL、QDQ 与安全门 | 7.0 | 6.5 | 6.5 | 5.5 | 6/10 | 篇幅冗长；仓库开发史偏重；组合候选的局部有效性尚未形成统一方法 | V4 引入 HCBA，将候选生成和块级认证统一成两阶段方法 | 已完成，回顾性评分 |
| V4 | 2026-08-24 | QDQ-Trust+HCBA；Qwen3-4B 最终 PPL 11.9894、六任务 64.34%、GSM8K flexible 72.55% | 7.0 | 7.0 | 6.5 | 5.5 | 5/10 | 无文内引用；仓库叙事偏重；未写 BF16 上界和 HCBA 成本；HCBA 仅单模型；理论表述偏重 | V5 加引用、算法、BF16 与成本；重写为科学观察；拆分证据范围并压缩理论 | 已完成正式审稿，待 V5 修订 |
| V5 | 2026-08-24 | 以两个科学观察重构全文；加入文内引用、算法、BF16 上界、恢复比例和 HCBA 483 秒成本 | 8.0 | 7.5 | 6.5 | 5.5 | 6/10 | HCBA 仅单模型；缺条件与独立选择对照；Llama 基线偏弱；完整 GPU-hours 与显存缺失 | 下一版优先补 HCBA 条件性消融，再补 Qwen3-8B HCBA 或公平公开基线 | 已完成正式审稿，继续实验迭代 |
| V6 | 2026-08-24 | 将固定自然层序升级为 Bi-HCBA；PPL 11.9767、六任务 64.47%、GSM8K flexible 74.07%；完整顺序和独立选择消融 | 8.5 | 8.0 | 7.5 | 5.5 | 6/10 | Bi-HCBA 仅 Qwen3-4B；双向策略仍属有限启发式；公开基线和完整成本不足 | 下一版优先验证 Qwen3-8B Bi-HCBA，并补条件翻转机制表 | 已完成正式审稿，继续跨模型迭代 |
| V7 | 2026-08-25 | 纳入 Qwen3-8B 与 Meta-Llama-3-8B 完整 Bi-HCBA；三模型 PPL 均改善，任务宏平均仅 4B 为正；重写为目标条件化方法 | 9.0 | 7.8 | 8.3 | 5.5 | 6/10 | 公开强基线不足；Llama 锚点偏弱；Bi-HCBA 不保证任务能力；理论仍为辅助性质 | 下一版优先复现协议兼容的官方 W3A16/G128 强基线，并统一完整成本 | 已完成正式审稿 |
| V8 | 2026-08-25 | 在证据不变条件下完成投稿式重写；以部署几何错位与组合收益错位统一动机，明确 QDQ-Trust 主方法与 Bi-HCBA 条件化扩展的层级 | 9.3 | 7.8 | 8.3 | 5.5 | 6/10 | 公开强基线仍缺；Llama 锚点偏弱；Bi-HCBA 任务收益混合；完整成本未统一 | 下一版只优先补完整公开 W3A16/G128 基线，不再靠文字润色抬高主张 | 已完成正式审稿 |
| V9 | 2026-08-25 | 完整复现 LightCompress Qwen3-4B OmniQuant W3A16/G128；QDQ-Trust 以 32 倍更少唯一校准 token 在 PPL 与六任务宏平均上均超过该公开强基线 | 9.4 | 7.9 | 8.9 | 5.5 | 7/10 | 公开强基线仍是单模型；格式非完全一致；Bi-HCBA 任务收益混合；理论较基础 | 同步分章节 LaTeX 和附录；资源允许时再补 Qwen3-8B 公开基线 | 已完成正式审稿，当前最新中文稿 |

说明：行文、创新、实验和理论采用 10 分制；ICLR 总评采用接近 OpenReview 的整体判断，不能解释为录取概率。V1 与 V3 的独立文件是 2026-08-25 补做的回顾性审稿，不冒充同日评审；其余版本保留当轮正式审稿记录。

## V1 到 V2

- 加入完整 1,319 题 GSM8K CoT，证明收益不只存在于 PPL 与多项选择任务。
- 加入 W2 的公平全预算结果，纠正早期小预算下对 W2 有效性的错误判断。
- 增加无 QDQ 机制干预、packed code 全量审计和 Meta-Llama-3-8B 的初始化器与目标 2×2 因子实验。
- 将主张收窄到 W3A16 quantizer-only PTQ，不承诺跨位宽普遍有效。

## V2 到 V3

- 将短稿扩展为摘要、引言、相关工作、动机、方法、实验、讨论、局限、结论和参考文献齐全的中文稿。
- 详细解释消费者接口、Band-RKL、Huber 重构、有限网格投影和安全回退。
- 明确不把 on-policy 蒸馏作为主方法，保留已有离线有效发现。
- 增加 W4 饱和区间和 W2 粗离散区间的边界讨论。

## V3 到 V4

- 新增 Held-out Counterfactual Block Acceptance，简称 HCBA。
- 将论文统一为“QDQ-Trust 受约束提议 + HCBA 条件接受”的两阶段方法。
- 把整体退化的消费者专家拆解为块级反事实替换，接受 13 个块并导出单一标准 checkpoint。
- Qwen3-4B W3 test PPL 从 QDQ-Trust 的 12.2790 进一步降到 11.9894，六任务宏平均保持在 64.34%。
- 新增验证风险单调性质、条件块价值分析和 HCBA 部署一致性审计。

## V4 正式审稿后的 V5 修改清单

- [x] 全文补充文内引用，核对论文会议与公开实现。
- [x] 把“仓库发现”重写为两个可复现的科学观察。
- [x] 在主结果加入 BF16 PPL 10.0557 与恢复差距。
- [x] 把 HCBA 选择耗时 483.01 秒加入成本报告。
- [x] 增加紧凑算法伪代码。
- [x] 将 QDQ-Trust 跨模型证据与 HCBA 单模型证据分表呈现。
- [x] 压缩基础理论性质，删除“理论创新”式表述。
- [x] 收窄结论，不把 W3 同协议领先写成广义量化 SOTA。
- [x] 完成 V5 后再次执行 ICLR 风格审稿并写入本表。

## V5 正式审稿后的下一轮清单

- [x] 复用现有 Qwen3-4B checkpoint，完成独立块评分一次性合并、自然层序 HCBA、反向层序 HCBA 的条件性消融。
- [x] 对冻结后的选择结果运行完整 WikiText-2 test PPL 和六任务，不使用 smoke 结果。
- [x] 根据消融把固定自然层序修订为 Bi-HCBA，并写入 V6。
- [ ] 审计 Qwen3-8B 是否已有可用消费者候选，再决定是否执行跨规模 HCBA。
- [ ] 只读审计公开 W3A16 基线的协议兼容性，禁止直接抄录不可比数字。

## V6 正式审稿后的下一轮清单

- [x] 从现有决策日志提取块 13、18、26 的独立、前向和反向条件改善，形成机制表。
- [x] 审计 Qwen3-8B 是否存在同定义消费者候选与完整 checkpoint。
- [x] 单卡顺序生成正式候选并运行 Qwen3-8B 前向与反向 HCBA、test PPL 和六任务。
- [x] 完整报告 Qwen3-8B 的 PPL 正、六任务宏平均负结果，不运行 smoke 实验。
- [x] 在 Meta-Llama-3-8B 上完成第三模型前向/反向、C4、test PPL 和六任务验证。
- [ ] 审计公开 W3A16/G128 基线的官方代码兼容性。

## V7 正式审稿后的下一轮清单

- [ ] 只读审计官方公开 W3A16/G128 基线的模型、格式、校准预算和导出兼容性。
- [ ] 若协议兼容，单卡顺序运行一个完整公开强基线，不运行 smoke 实验。
- [ ] 统一记录锚点、候选生成、双向选择与评测的总 wall time、峰值显存和 GPU-hours。
- [ ] 不做种子消融；如需置信区间，对固定预测执行 paired bootstrap。
- [ ] 英文 LaTeX 版本继续压缩边界说明，并保持三模型混合结果进入主文。

## V7 到 V8

- 在不新增实验结果的前提下，重写摘要、引言、问题定义、方法与讨论。
- 删除论文内部的版本号和仓库开发史措辞，将方法组织为两个可复现失效模式及其对应解法。
- 明确 QDQ-Trust 是跨模型稳定的主方法，Bi-HCBA 是面向声明语言建模风险的条件化扩展。
- 将消费者接口、Band-RKL、Huber 重构和梯度投影统一为候选生成器，避免组件列表式创新。
- 修正 Bi-HCBA 的 $\arg\min$ 数学记号，并统一 post-QDQ、packed checkpoint 与 token 预算表述。
- 对全文执行 humanizer 审计，压缩宣传式措辞、机械转折与重复边界说明。

## V8 正式审稿后的下一轮清单

- [ ] 完整复现一个 Qwen3 兼容的公开 W3A16/G128 强基线，运行 WikiText-2 test PPL 与六项 lm-eval 任务。
- [ ] 逐项报告量化格式、对称性、group size、校准 token、可训练参数和导出形式，避免不公平横比。
- [ ] 统一记录锚点训练、候选生成、双向选择与评测的总 wall time、峰值显存和 GPU-hours。
- [ ] 不做种子消融；如需区间，对固定 checkpoint 的逐样本预测执行 paired bootstrap。
- [ ] 新实验完成前不扩大 SOTA 主张，保留 QDQ-Trust 主方法与 Bi-HCBA 条件化扩展的当前定位。

## V8 到 V9

- 固定 ModelTC/LightCompress 提交 `86f564ddb1d6548b228c67a10509a4ed7264345c`，补齐 Qwen3 block 返回值和 rotary embedding 接口兼容。
- 使用单张 A100 完成 OmniQuant 非对称 W3A16/G128、128×2048 校准 token、20 epochs 的完整量化。
- 从冻结 checkpoint 完成 WikiText-2 raw test PPL2048 和 ARC-C、ARC-E、HellaSwag、LAMBADA、PIQA、WinoGrande 六项全量评测。
- OmniQuant 取得 12.3398 PPL 和 63.49% 宏平均；QDQ-Trust 为 12.2790 和 64.28%，Bi-HCBA 为 11.9767 和 64.47%。
- 在论文主表和逐任务表加入公开基线，并明确非对称性、32 倍唯一校准 token、21.33 倍名义 token-iterations 与 fake-dequant 输出差异。
- 保存固定提交、配置、补丁、日志、manifest、checkpoint SHA-256、PPL、六任务 raw metric 和失败恢复记录。
- 按 ICLR 审稿结果，将实验评分从 8.3 提升到 8.9，总体评分从 6/10 提升到 7/10。

## V9 正式审稿后的下一轮清单

- [x] 将 V9 中文稿同步到分章节 LaTeX；完成公式、环境、引用 key 和输入文件的静态审计。
- [ ] 在具备 XeLaTeX 或 LuaLaTeX 的环境中完成 PDF 编译，检查表格宽度、浮动体和中文字体；当前机器没有 TeX 引擎。
- [x] 在附录记录公开基线固定提交、兼容补丁、完整配置、checkpoint 哈希和 fake-dequant 部署差异。
- [ ] 若资源允许，在 Qwen3-8B 上复现同一公开 OmniQuant；否则保持跨模型主张不扩大。
- [ ] 不做种子消融；如需区间，对固定预测做 paired bootstrap。
- [ ] 保持 QDQ-Trust 为主贡献，Bi-HCBA 为目标条件化扩展。

## V13 到 V14

- 按 `research_taste.md` 重新固定“现象优先”叙事：Figure 1 保留五模型局部候选整体失效，不以复杂 pipeline 开场。
- 补齐 Qwen3-4B/8B 的完整预算 GPTQModel-v7；四个 Qwen3 尺度现均包含 GPTQ、OmniQuant、AutoRound、DPRQ 与 TesseraQ 邻域比较。
- 完成 Qwen3-32B TesseraQ native packed 评测，并按实际平均位宽构建四尺度 Pareto 图。
- 完成 Qwen3-14B 严格固定码配对：部署 SSE 降低 95.924%，PPL 基本不变、宏平均仅提高 0.0878 个百分点。
- 基于该反证，不再把固定码 scale 投影包装为主要质量创新；将其定位为部署正确性步骤与“局部误差不等于完整行为”的机制证据。
- 将主方法重写为条件边际价值问题，补充传播近似、部署位移界、完整模型风险向量和认证集经验单调性。
- 主表改用实际或等价端到端平均位宽，诚实保留 8B/32B 轻微回退、14B/Llama-8B TesseraQ 优势与 32B 多点 Pareto。
- 新增完整中文 V14、分章 LaTeX、V14 附录、两张可编辑矢量图及静态源文件审计报告。
- 当前机器仍无 TeX 引擎；Llama-3.1-70B、真实 W3 kernel、VQRound/D²Quant 统一复现仍是未完成门禁。

## 对应文件

- V1：`papers/paper_zh_v1.md`
- V2：`papers/paper_zh_v2.md`
- V3：`papers/paper_zh_v3.md`
- V4：`papers/paper_zh_v4.md`
- V5：`papers/paper_zh_v5.md`
- V6：`papers/paper_zh_v6.md`
- V7：`papers/paper_zh_v7.md`
- V8：`papers/paper_zh_v8.md`
- V9：`papers/paper_zh_v9.md`
- V10：`papers/paper_zh_v10.md`
- V11：`papers/paper_zh_v11.md`
- V12：`papers/paper_zh_v12.md`
- V13：`papers/paper_zh_v13.md`
- V14：`papers/paper_zh_v14.md`
- V14 中文 LaTeX 主文件：`qdq_trust_v14.tex`
- V14 复现附录：`appendix/additional_results_v14.tex`
- V9 中文 LaTeX 主文件：`qdq_trust_v9.tex`
- V9 复现附录：`appendix/additional_results_v9.tex`
- V1 回顾性审稿：`reviews/iclr_review_v1_retrospective_20260825.md`
- V2 审稿：`reviews/iclr_readiness_v2_20260823.md`
- V3 回顾性审稿：`reviews/iclr_review_v3_retrospective_20260825.md`
- V4 审稿：`reviews/iclr_review_v4_20260824.md`
- V5 审稿：`reviews/iclr_review_v5_20260824.md`
- V6 审稿：`reviews/iclr_review_v6_20260824.md`
- V7 审稿：`reviews/iclr_review_v7_20260825.md`
- V8 审稿：`reviews/iclr_review_v8_20260825.md`
- V9 审稿：`reviews/iclr_review_v9_20260825.md`
- 顶会写作参照：`reviews/top_conference_writing_reference_20260824.md`
