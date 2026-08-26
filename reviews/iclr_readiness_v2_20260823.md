# QDQ-Trust v2 ICLR 就绪性审计

## 审计结论

**结论：达到“可辩护的 ICLR 投稿候选”标准，但不能承诺录取。** 当前工作已经不是单纯工程调参：有明确的新约束对象、可审计算法、相对锚点证书、端到端传播界、机制干预、跨规模/跨架构结果和困难生成证据。严格证据门与论文源文件门均通过。

## 最强论据

1. **方法新颖性**：QDQ-Trust 约束的是相对可靠 packed 锚点的 post-QDQ 部署位移，而不是连续 scale/rounding 参数范数、代码翻转数或普通 FP-weight MSE；该量统一覆盖 code assignment 与 scale 漂移。
2. **理论闭环**：相对锚点重构界给出 $(1+\sqrt\delta)^2$ SSE 上界；局部响应界与多层 telescope bound 将部署位移连接到传播风险。论文明确这些是条件上界，不是准确率保证。
3. **因果机制**：固定模型、数据、预算和路由目标，只移除 QDQ 后，Qwen3-4B W3 的 PPL 与六任务宏平均都低于仓库基线；恢复 QDQ 后两者同时反转。
4. **跨设置证据**：Qwen3-4B、Qwen3-8B、Meta-Llama-3-8B 均有 W3 正结果。Llama 完整 2×2 表揭示 initializer--objective 强互补，而不是隐藏配方差异。
5. **困难推理**：完整 GSM8K CoT flexible EM 58.61%→71.80%（+13.19pp），strict EM 62.24%→68.92%（+6.67pp）。
6. **诚实边界**：W4 混合结果和全预算 W2 失败都被保留；validation-only 安全门返回仓库模型，没有用 PPL-only 改善掩盖下游退化。

## 强基线充分性

W3 主表包含同预算仓库 AutoRound/MSE 与同 token GPTQModel 7.0，候选对 GPTQ 的六任务为 6/0/0。仓库中没有可直接公平运行的 OmniQuant 实现；AutoAWQ 导出只支持 W4，不是 W3 算法基线。FOCUS/BATQuant 是 FP4 格式方法，ReQAT/QUASAR 是大预算全权重 QAT，均不与本研究的 integer W3、quantizer-only PTQ 约束完全同类。论文应继续把它们放在相关工作和资源/能力边界比较中，而不是制造不可比的同表数字。

## 仍可能被审稿人攻击的点

1. **理论紧致性**：重构与 telescope 界较基础，实际 Lipschitz 常数未估计。防守点应是“理论定义了正确的受控对象，机制消融验证其必要性”，不要宣称界能预测任务准确率。
2. **更多最新直接基线**：若出现支持 integer W3、冻结 FP 权重、相近 token 预算的新方法，需要补同协议对照。目前已核验的 2026 论文大多使用 FP4、ternary 或全 QAT，不直接可比。
3. **FP generation recovery**：GSM8K 尚无 FP 模型同协议结果，当前只能声称超过仓库 W3 基线，不能声称恢复百分比或超过 FP。
4. **PDF 构建**：源文件审计通过，但本机无 LaTeX compiler，PDF 未编译。提交前必须在有 TeX 环境的机器上执行一次官方模板编译并检查页数、表格浮动和匿名信息。
5. **开放生成/指令遵循**：当前困难生成只有 GSM8K，尚未覆盖 IFEval 或开放式 judge。它是增强项，不应在现稿中暗示已验证。

## 投稿主张建议

主张应限定为：在 W3A16 quantizer-only PTQ 中，部署流形信赖域使行为感知目标可安全利用，在小校准预算和零额外推理参数下稳定超过仓库 AutoRound/MSE 与同 token GPTQ；证据跨两个 Qwen3 规模和一个 Llama 架构，并在 GSM8K 上显示更大的长链推理收益。

不要主张：普遍优于所有位宽、优于全权重 QAT、严格保证下游非退化、或已经超过 FP reasoning。W2 与 W4 反例应主动写入限制，反而增强可信度。

## 核验证据

- 严格门：`bash code/research_propagation/critic_gate.sh`，74 passed
- 论文源审计：`code/research_propagation/results/paper_source_audit_v2_20260823-0945.json`，passed=true
- 机器证据清单：`code/research_propagation/results/iclr_evidence_manifest.json`，missing=[]
- 主论文：`qdq_trust_v2.tex`
- 中文论文：`papers/paper_zh_v2.md`
