# V18 论文源文件与 Qwen3-32B CIRS 证据审计

## 实验目的

验证 `qdq_trust_v18.tex` 与中文稿 `papers/paper_zh_v18.md` 是否完整纳入 Qwen3-32B CIRS 正式结果，并确保方法复杂度、实际平均位宽、PPL、六任务宏平均、交互统计、有限分辨率门和格式桥数字均能由机器可读实验产物追溯。

## 实验原理

审计器递归解析 LaTeX `input` 闭包，检查引用、图文件、标签、环境和花括号平衡，并从正式 JSON 结果动态生成应出现在论文中的证据字面量。V18 在继承 V17 的跨尺度证据后，新增读取 Qwen3-32B CIRS 的 `quality_gate.json`、`interaction_risk_selection.json`、`finite_resolution_selection.json` 与 `composition.json`。同一组 54 个证据字面量必须同时出现在 LaTeX 源文件闭包和中文 Markdown 稿中。

## 实验配置

- 主文档：`qdq_trust_v18.tex`
- 中文稿：`papers/paper_zh_v18.md`
- 32B 结果目录：`code/research_propagation/results/qwen3_32b_w3_cirs_finite_8x24_20260906-124355`
- PPL：WikiText-2 raw test，sequence length 2048
- 六任务：ARC-Challenge、ARC-Easy、HellaSwag、LAMBADA、PIQA、WinoGrande
- CIRS 筛选/认证：WikiText-2 validation 8+24 个互斥片段；64 个单块；冻结 $K=40$ 短名单；780 个块对；36 个精确候选
- 随机性：固定单一配置，不进行种子消融
- 审计工具：`code/research_propagation/audit_paper_sources.py`
- 图生成器：`code/figures/generate_qwen3_pareto_v18.py`

## 实验步骤

1. 从 V17 源文件建立独立 V18 版本，保持旧版本不可变。
2. 将 32B CIRS 的方法复杂度改写为 $L+\binom{K}{2}=O(L+K^2)$，明确短名单在认证前冻结。
3. 将 32B 正式 packed 结果、交互统计、认证半径和 `qzeros` 格式桥写入摘要、引言、方法、主实验、附录、局限性与结论。
4. 更新四尺度同位宽 Pareto 数据和图，人工检查 32B 面板的 Pareto 连线与标记。
5. 执行 V18 证据审计，并检查 LaTeX/Markdown 两份稿件的缺失证据和资源引用。

## 实验结果

- 源文件审计：通过。
- 证据字面量：54/54，LaTeX 缺失 0 项，中文稿缺失 0 项。
- 引用、图文件、标签、环境与花括号：均无错误。
- 32B CIRS：3.759005 bit/parameter，8.2412 PPL，73.7052% 六任务宏平均。
- 相对同位宽 TesseraQ：PPL 改善 0.8860%，宏平均提高 0.1104 个百分点，构成严格双指标胜出。
- 相对 OmniQuant：PPL 高 0.2314%，宏平均高 0.2188 个百分点；相对 AutoRound：PPL 低 3.8359%，宏平均低 0.0122 个百分点。结论限定为新增 Pareto 折中点，不宣称全面 SOTA。
- 交互证据：780 个块对中 379 个负 NLL 交互；31/36 个精确候选安全；最终接受 11 个块。
- 认证证据：NLL 改善 0.008580，margin/flip-rate 回退绝对值为 0.002462/0.000658，均低于对应有限分辨率。
- 格式审计：77 个 `qzeros` 张量完成格式桥接，反量化零点保持不变。
- Pareto 图人工检查：通过；32B 前沿依次包含 OmniQuant、CIRS 与 AutoRound，TesseraQ 被 CIRS 严格支配。
- 回归测试：`PYTHONPATH=code pytest -q code/research_propagation/tests code/research_propagation/test_model_identity.py code/public_baselines`，153 项全部通过；另通过 Ruff、两份 CIRS runner 的 Bash 语法检查和 `git diff --check`。

机器审计结果保存在 `code/research_propagation/results/paper_v18_source_audit_20260906-213452.json`。

## 已知限制

当前环境没有可用 LaTeX 编译器，因此未执行 PDF 编译；源文件结构、资源闭包和证据一致性已经通过静态审计。CIRS 尚未在 Llama 模型族和不同校准分布上验证，32B 的 $K=40$ 单块短名单也可能遗漏筛选外的高价值高阶交互。
