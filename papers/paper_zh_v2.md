# QDQ-Trust：面向低比特大语言模型量化器优化的部署流形信赖域

## 摘要

可学习后训练量化通过优化舍入、截断和尺度参数改善低比特语言模型，但很小的连续参数更新也可能跨越大量离散量化边界，使最终部署模型发生灾难性退化。本文提出 QDQ-Trust：以可靠量化锚点为参照，直接在量化—反量化后的部署权重上定义信赖域，并用每层锚点自身的量化误差归一化位移预算，从而统一约束 rounding、clipping 和 scale。方法冻结全部全精度权重，不保留推理期 adapter；中间块使用稳健响应重构，末块使用词表分布监督。Qwen3-4B W3A16 上，方法将 WikiText-2 PPL 从 15.90 降至 12.28，将六任务平均准确率从 61.15% 提升至 64.28%，并将完整 GSM8K CoT flexible exact match 从 58.61% 提升至 71.80%。Qwen3-8B 上 PPL 降低 20.59%，六任务平均提升 2.22 个百分点。Meta-Llama-3-8B 上，完整初始化—目标因子实验识别出强互补交互，test PPL 降低 56.44%，六任务平均提升 14.17 个百分点且六项全部获胜。去掉 QDQ 约束后 Qwen 收益反转，说明部署几何而非损失替换本身是 W3 脆弱区间的必要机制。全预算 W2 实验则发现强重构锚点更优，验证集安全门会拒绝候选，而不是用退化模型替换仓库结果。

**关键词：** 大语言模型量化；后训练量化；可学习舍入；信赖域；部署安全；推理能力

## 1 引言

量化器优化通常在连续代理参数上进行，而部署模型由离散量化码和尺度共同决定。代理空间的欧氏距离无法反映离散代码跨界：小更新可能改变大量代码，大更新也可能仍处于同一量化单元。QDQ-Trust 因此直接约束真实量化—反量化权重相对可靠锚点的位移，并以锚点量化残差归一化，使不同层共享可解释的无量纲预算。

本文贡献包括：

1. 提出 post-QDQ 部署权重信赖域，以及相对锚点的重构误差证书、确定性抽样投影与 packed checkpoint 全量审计；
2. 按消费者接口路由中间响应保持和末端词表行为监督，并显式记录初始化器、wrapper、实际目标和部署约束的有效组件；
3. 通过无 QDQ 消融证明约束的因果必要性；
4. 在 Qwen3-4B/8B 和 Meta-Llama-3-8B 上验证 PPL 与规定六任务，并在完整 GSM8K CoT 上获得 13.19 个百分点提升；
5. 提供只使用 validation 的仓库锚点回退机制，并用全预算 W2 反例限定方法边界。

## 2 相关工作

GPTQ 使用近似二阶信息执行顺序权重重构，AWQ 和 OmniQuant 根据激活统计调整尺度或等价变换，AutoRound 使用少量校准数据优化 rounding 与 clipping。2026 年近期工作进一步证明小参数量化流形具有明显修复能力：FOCUS 只学习 FP4 scale relaxation，CAT-Q 学习三值量化调制与阈值，BATQuant 学习符合 MXFP4 block 的变换与 clipping。它们主要优化静态重构或特定硬件格式；QDQ-Trust 的区别是以可靠 packed 锚点为中心，约束 rounding、clipping、scale 共同诱导的真实部署位移。

另一类全量 QAT 工作追求更强恢复。ReQAT 针对 FP4 推理中的低熵 digit/operator token 使用 trace-aligned QAT，QUASAR 在全权重 QAT 中持续执行 saliency-weighted reconstruction。这些方法使用数千万到数亿训练 token 并更新模型权重。本文不试图用少量量化器参数学习新知识，而是在小校准预算、冻结 FP 权重、零额外推理参数的约束下修复量化损伤。

## 3 方法

设冻结权重为 $W_l$，量化器参数为 $\phi_l$，部署权重为 $\widehat W_l(\phi_l)=Q_{\phi_l}(W_l)$。锚点为 $\widehat W_l^0$，锚点量化残差为 $E_l^0=W_l-\widehat W_l^0$。本文约束

$$
\rho_l(\phi_l)=\frac{\|\widehat W_l(\phi_l)-\widehat W_l^0\|_F^2}{\|E_l^0\|_F^2+\epsilon}\le\delta_l.
$$

每次优化器提出候选后，在锚点—候选线段上搜索最大的抽样可行步长；可行性由真实 QDQ 运算判断。中间块优化 Huber 响应重构，末块通过冻结 norm 与 LM head 优化合法的 top-k 加 tail Band-RKL/FKL。基础模型权重不进入优化器，最终只导出标准量化 code 和 scale。

若某层满足精确 QDQ 约束，则由三角不等式可得

$$
(1-\sqrt{\delta_l})_+\|E_l^0\|_F
\leq \|W_l-\widehat W_l\|_F
\leq (1+\sqrt{\delta_l})\|E_l^0\|_F.
$$

因此候选重构 SSE 相对锚点不超过 $(1+\sqrt{\delta_l})^2$。这个证书允许普通 MSE 略微变差以换取行为目标改善，同时限制相对可靠锚点的偏移。实现使用确定性哈希分层抽样约束，因此不能把优化期预算误写为全模型严格上界，必须配合 packed checkpoint 全量审计。

W2/W3 配方保留 AutoRound 的 activation-imatrix scale search 和 WrapperV2 初始化，但 runner 在构造后重新绑定损失，扩展自带的 trimmed-MSE 并未执行。Meta-Llama-3-8B 的 2×2 因子实验表明，初始化器和目标不是两个独立可加组件，而存在强互补交互。

最终选择只读取 validation PPL 与行为一致性指标。任何指标超过非退化容差即返回仓库 checkpoint；test、六任务和 GSM8K 不参与选择。

## 4 实验

### 4.1 Qwen3 W3 主结果

主实验使用 W3A16、group size 128、Pile-10k 16×512 校准、30 次迭代。PPL 使用 WikiText-2、sequence length 2048；准确率使用 ARC-C、ARC-E、HellaSwag、LAMBADA、PIQA、WinoGrande。

Qwen3-4B 上，仓库 MSE/GPTQ/QDQ-Trust 的 PPL 分别为 15.90/12.97/12.28，六任务平均分别为 61.15%/60.92%/64.28%。QDQ-Trust 对两个基线的六任务均为 6 胜 0 平 0 负。Qwen3-8B 上，PPL 从 14.49 降到 11.51，六任务平均从 65.27% 提升至 67.49%，5 胜 1 平。

### 4.2 因果组件与部署审计

去掉 QDQ 但保留相同路由损失后，Qwen3-4B PPL 恶化到 18.59、六任务平均降至 60.64%；恢复 QDQ 后达到 12.28 和 64.28%，证明 QDQ 是必要组件。精确审计覆盖 252 个张量和 36.33 亿个量化码，候选相对锚点有 1.1618% 的代码变化，全局 post-QDQ 位移比为 0.11818。候选普通权重 SSE 略差但下游行为更好，排除了普通 MSE 最小化解释。

### 4.3 GSM8K 困难推理

完整 1,319 道 GSM8K CoT 上，仓库 MSE 与 QDQ-Trust 的 flexible exact match 分别为 58.61% 和 71.80%，绝对提升 13.19 个百分点、相对提升 22.51%；strict exact match 从 62.24% 提升到 68.92%，绝对提升 6.67 个百分点。两个答案抽取口径均改善，说明结果不是评测解析器偶然性。该结果支持传播动机：长链自回归生成对量化扰动更敏感，因此部署空间控制的收益会比普通多项选择平均更明显。

### 4.4 跨架构交互

Meta-Llama-3-8B 的完整 2×2 因子实验表明：标准初始化下 LOQ+QDQ 的 validation PPL 为 41.53，imatrix/WrapperV2 下 MSE 为 1347.40，只有两者组合达到 8.37；最强仓库锚点为 19.85。冻结 test PPL 从 18.69 降至 8.14，六任务平均从 54.56% 提升至 68.73%，六项全部改善。NLL difference-in-differences 为 -5.8194，支持强互补交互而非简单加法。

### 4.5 W4 与 W2 边界

W4 上候选 PPL 更好但六任务平均下降 0.17 点，因此安全门返回仓库模型，不将混合结果包装为全面胜出。

W2 全预算公平实验将两臂都提升到 512×2048 校准、1000 iterations、batch size 8。强 MSE 锚点的 validation/test PPL 为 30.03/28.93，QDQ-Trust 为 39.07/37.79，候选在 test 上退化 30.62%，被 validation 安全门拒绝。早期小预算结果之所以相反，是因为 MSE 基线严重欠优化。该反例说明 W3 有效的固定行为目标和固定相对位移预算不能无条件迁移到更离散的 W2 流形。

## 5 结论

QDQ-Trust 将可学习 PTQ 的稳定性约束放在真实部署空间中。在 W3 脆弱区间，它能保留行为感知损失带来的收益并避免无约束优化崩溃，证据覆盖两个 Qwen3 规模、Meta-Llama-3-8B、六个规定任务、完整 GSM8K CoT 和 packed-code 审计。完整初始化—目标因子实验进一步揭示非加性交互。W4 混合结果与 W2 全预算失败则限定了当前方法：未来应根据离散代码稳定性和传播敏感度自适应路由目标与信赖域，而不是跨位宽使用固定配方。

## 参考文献

1. Frantar et al. GPTQ, 2022.
2. Lin et al. AWQ, 2023.
3. Shao et al. OmniQuant, 2023.
4. Cheng et al. AutoRound, 2023.
5. Yan et al. FOCUS, 2026.
6. Li et al. BATQuant, 2026.
7. Wang et al. CAT-Q, 2026.
8. Lee et al. ReQAT, 2026.
9. Counathe et al. QUASAR, 2026.
