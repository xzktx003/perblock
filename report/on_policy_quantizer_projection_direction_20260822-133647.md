# On-Policy Quantizer Projection：面向 ICLR 的低比特量化研究方向分析

生成时间：2026-08-22 13:36:47（Asia/Shanghai）
研究阶段：方向论证，尚未启动实验
仓库：`perblock`

## 1. 结论先行

我赞成加入 On-Policy 训练，但不建议把方法做成“量化学生生成回答，再做普通 KL/DPO”。近期已经出现一个公开的 [On-Policy Quantization 空结果](https://github.com/tom-pollak/on-policy-quantization)：Qwen3-4B INT4 上，最优 off-policy、mixed、on-policy 五任务均值分别为 0.650、0.647、0.648，差异约 0.3%；训练步数增加 20 倍后，训练损失下降 42%，评测仍没有一致提升。

更有机会达到 ICLR 级别的方向是：

> 将低比特模型看成受离散硬件约束的策略流形，在当前量化模型自己访问的生成前缀上，用浮点教师的 token 分布、决策边界和跨层传播敏感度，只更新 clipping、scale、zero-point/rounding relaxation 等量化参数，把浮点策略投影到可部署的量化策略流形。

暂定名：**On-Policy Quantizer Projection（OPQP）**，也可在定稿时改为 **Policy-Risk Adjoint Quantization（PRAQ）**。

这个方向的核心不是“On-Policy 数据”四个字，而是以下统一对象：

1. 学生 occupancy：训练状态来自当前量化学生真实访问的 prefix；
2. 轨迹投影：目标具有自回归 trajectory reverse-KL 的严格解释；
3. 风险选择：只重点修复可能导致量化决策翻转和长程级联的 token；
4. 量化流形：只更新可折叠、可部署的量化参数，不训练原始权重；
5. 码空间信赖域：直接控制离散 code flip，而不只约束连续 scale 的欧氏变化；
6. 传播定价：用 output Fisher/adjoint 把序列风险分配回各 block 的量化误差。

如果只做 clipping/scale 的普通蒸馏，创新性不足，因为 FOCUS、OmniQuant、CAT-Q、BATQuant 等已经证明过小参数量化优化。若只做普通 On-Policy KL，效果风险又已经被上述空结果直接暴露。因此，论文必须把“student occupancy + risk-triggered projection + code trust region + propagation metric”作为单一理论方法，而不是若干工程技巧相加。

## 2. 先澄清 SODA：它不是量化基线

[SODA](https://arxiv.org/abs/2604.03873) 是黑盒强弱模型蒸馏，而不是 PTQ/QAT：

- 教师是 GPT-5-Chat，只使用教师文本，不访问 logits、hidden states 或梯度；
- 数据约 192K 条 LMSYS prompts；
- 学生是 Qwen2.5-3B/7B-Instruct、Llama-3.2-3B-Instruct、Llama-3.1-8B-Instruct；
- 先做 3 epochs SeqKD/SFT，再从 warmup checkpoint 做 1 epoch DPO；
- rejected response 是基础学生在训练前一次性生成的静态快照；
- 评测是 LMSYS、Dolly、Self-Instruct、Vicuna 上的 GPT-4o judge score。

SODA 相对 GAD 的 16 个模型/数据集格子中，14 个严格胜、1 个平、1 个负，即论文所说的“15/16 match or outperform”。16 格均值约提升 0.87 分。唯一失败是 Qwen2.5-3B 的 Dolly：46.1 对 46.7；唯一平局是 Qwen2.5-7B 的 Vicuna：均为 51.4。

SODA v5 还有一个对本项目很重要的负面消融：周期性刷新当前学生负样本反而变差。Qwen-3B 从静态 49.2 降到 step-100 的 48.5、step-200 的 47.8；Llama-3B 从 49.1 降到 48.1、47.4。这说明“fresh student response = 更好的 rejected response”不成立，因为新回答未必严格劣于教师，序列级 DPO 会错误地 unlearn 合理模式。

这不否定本报告建议的 On-Policy 量化方法，因为二者监督对象不同：

- SODA 对完整回答构造正负偏好，且训练完整学生模型；
- OPQP 在量化学生访问的同一 prefix 上比较 FP/Quant token 条件分布，只调整量化器；
- FP 教师 logits 对本项目是可访问的，没有理由丢弃成黑盒 response-level DPO；
- 风险过滤和信赖域可以避免把“并不差的学生回答”整体当负样本。

因此，“超过 SODA”需要分成两种含义：

1. 若用户实际指 SOTA：应在相同量化协议下超过 AutoRound、OmniQuant、GPTQ/AWQ、PiSO、SchurQuant 等强量化方法；
2. 若确实指 SODA：应做端到端保持实验 `SODA-FP → naive quantized SODA → static quantizer KD → SODA + OPQP`，比较量化后的能力保持。不能把 SODA 的全参数知识蒸馏分数与 W2/W3 PTQ 分数直接横比。

## 3. 近半年最相关的前沿工作与创新边界

| 工作 | 关键设定与结果 | 对本项目的约束/机会 |
|---|---|---|
| [FOCUS](https://arxiv.org/abs/2608.01847) | 冻结原始权重，只优化 FP4 block scale 和 relaxation coefficient；约 1,248 条 WikiText2、seq 2048、1 epoch。Qwen3-4B NVFP4 零样本均值 67.05，FP16 为 68.25；Qwen3-8B 为 71.37 vs 71.54。 | 不能声称“首次只训练 scale”。其训练仍是静态 teacher-forced prefix，没有 student occupancy、轨迹 KL 和 code-space trust region。 |
| [QUASAR](https://arxiv.org/abs/2608.13966) | 全量化权重 QAT；Qwen3-4B-Thinking、Llama3.1-8B；INT2/3/4 group 128；约 246M QAD tokens。INT2 八任务均值 Qwen 53.2 vs BitDistiller 48.9，Llama 59.5 vs 56.0。 | W2/W3 的主要高成本标杆。我们的可信目标应先是显著更好的参数/数据/算力 Pareto，再争取 reasoning 子集局部超过。 |
| [ReQAT](https://arxiv.org/abs/2606.15682) | reasoning QAT，140M–350M tokens，训练完整量化模型。R1-Qwen-14B NVFP4 W4A4KV4 的 AIME 从直接 PTQ 50.13、普通 QAT 58.86 提至约 65.6。 | 不能声称首次 reasoning/entropy-aware QAT；其仍重放固定 BF16 reasoning traces，没有量化学生错误前缀。 |
| [CAT-Q](https://arxiv.org/abs/2606.26650) | W1.58A16/A8，约 1M calibration tokens，优化调制量、阈值和 soft-to-hard ternarization。Qwen3-8B 五任务均值 61.76，高于 TernaryLLM+KD 的 60.04。 | 证明低维量化参数可以很有效，但数学/代码能力仍严重退化，说明静态局部重构不足。 |
| [BATQuant](https://arxiv.org/abs/2603.16590) | 学习 block affine transform 和 clipping；128×2048 reasoning calibration samples。Qwen3-8B W4A4 非推理均值 68.70，恢复率 95.84%。 | 与本仓库 block reconstruction 很接近，但仍是静态 prefix 和 layer-output MSE。 |
| [PiSO](https://arxiv.org/abs/2606.10890) | 对 RTN scale space 分段，并在每段求 channel scale 的闭式最优解，可结合 GPTQ/Qronos。 | scale 选择本身已有很强优化，论文不能只靠“更好地找 scale”；应转向状态分布和序列风险。 |
| [SchurQuant](https://arxiv.org/abs/2608.15567) | Schur complement 离散优化、精确 row scale/zero-point 更新、teacher top-1 mismatch token weighting。六任务均值 2-bit 50.83 vs GPTQ 39.25，3-bit 65.11 vs 62.69。 | token weighting 和离散优化本身已被占据；我们的差异必须是 student occupancy 和轨迹传播，而不是又一个静态权重。 |
| [ICBQ](https://arxiv.org/abs/2608.09595) | chunk seam revisit 与收缩性分析，覆盖多个 Llama/Qwen 模型的 W2/W3。 | 单纯修改 block 顺序或 revisit schedule 难成为主要创新，但可作为高效实现机制。 |
| [TurboBoA](https://github.com/SamsungLabs/TurboBoA) | ICLR 2026；联合量化多个输出通道、补偿前序层量化输入偏差，并对 adaptive grid/qparams 做 coordinate-descent refinement；官方实现已公开。 | “考虑前序量化误差”“adaptive qparam”“坐标下降调 scale”均不能单独作为新意；OPQP 必须依靠自回归 occupancy 和轨迹投影区分。 |
| [TrOPD](https://arxiv.org/abs/2606.01249) | student rollout 上使用 teacher/student ratio trust region；Qwen3-SFT-1.7B 多领域均值 51.73，普通 OPD 48.29。 | 不能声称首次 On-Policy 蒸馏；可以借鉴稳定化思想，但要定义量化码空间的独有信赖域。 |
| [TIP](https://arxiv.org/abs/2604.14084) | 同时选择高 student entropy token，以及低熵但师生分歧大的 token；约 50% token 可匹配或超过全 token OPD。 | 不能只做 entropy weighting；量化错误常是低熵但过度自信的决策翻转。 |
| [On-Policy Quantization null result](https://github.com/tom-pollak/on-policy-quantization) | Qwen3-4B、TorchAO INT4 QAT、Tulu-3、默认 LoRA rank 32。off/mixed/on-policy 五任务均值 0.650/0.647/0.648。 | 直接排除“裸 On-Policy + generic KL + W4”路线；其没有只训练 quantizer，也没有风险选择、传播定价和码空间约束。 |

该 GitHub 仓库已通过 Agent Reach 推荐的 `gh` 路径核验了 README、`config.py`、`train.py`、on/off-policy 配置和 trainer 实现。它不是同行评审论文，结论应作为高价值负面先验和实验对照，而不是唯一文献证据。

代码可用性核验：截至报告生成时，按论文名与 arXiv 编号通过 GitHub CLI 和 Agent Reach 网页检索，尚未找到 FOCUS（量化版本）、QUASAR、SchurQuant、CAT-Q 的对应官方实现；检索到的同名 `sands-lab/FOCUS` 是 diffusion LLM 推理系统，并非本报告中的量化论文。TurboBoA 官方代码则已确认可访问。实验时应将“直接运行官方代码”和“依据论文自行复现”明确分开，避免基线实现质量不对等。

## 4. 仓库现有方法能提供什么，不能提供什么

本仓库的 AutoRound 主线已经冻结原始浮点权重，只训练以下 FP32 latent quantizer parameters：

- `value`：rounding offset；
- `min_scale`、`max_scale`：上下界 clipping/scale；
- `act_max_scale`：激活量化时的 scale。

这意味着用户提出的“只训练 CLIP 系数、scale”在实现上完全可行，而且不需要 LoRA。建议把 CLIP 明确写成 clipping coefficient，避免与视觉语言模型 CLIP 混淆。

仓库已有可信组件包括：

- AutoRound rounding/clipping 参数化；
- Band-RKL 的 top-K + tail 分布蒸馏；
- LOQ 的中间 block 重构/末端分布目标；
- ALS 的层级 loss selection；
- quantized-prefix hidden input；
- 本地 JSON/JSONL 和混合校准集加载；
- hybrid online rerank 的 prompt/trajectory 候选生成能力。

但当前方法只有“hidden-state 半在线”：后续 block 会接收前面已量化 block 的 hidden states，token 序列本身仍来自固定校准集。它没有覆盖真正的自回归 exposure shift：

\[
d_{\mathrm{calib}}(y_{<t}) \neq d_{\pi_\phi}(y_{<t}).
\]

已有结果也说明继续做 loss scalar 调权不够：

- Pile 上 LALW+ALS 0.6461 vs MSE 0.6457，提升很小；
- Arabic 上 0.6450 vs 约 0.6384，有一定信号；
- GSM8K 上 LOQ 0.6480 vs MSE 0.6443；
- LALW 在 momentum=0 的 SignSGD 下可能只是正 scalar no-op；
- 替换成真实生效的 LALR 后，完整七任务 0.6404，低于 ALS 0.6428 和历史 LALW+ALS 0.6450。

所以当前仓库足以作为 OPQP 的工程底座，但现有 Band-RKL + LOQ + ALS 本身还不构成 ICLR 级理论贡献。

## 5. 核心理论：为什么 On-Policy 在这里有严格对象

### 5.1 轨迹 reverse-KL 的链式分解

令浮点教师策略为 \(\pi_F\)，量化学生为 \(\pi_\phi\)，其中 \(\phi\) 只包含 quantizer parameters。对同一 prompt 的完整自回归轨迹 \(\tau\)：

\[
D_{\mathrm{KL}}(P_\phi(\tau)\Vert P_F(\tau))
=
\mathbb E_{\tau\sim P_\phi}
\sum_t
D_{\mathrm{KL}}\!\left(
\pi_\phi(\cdot\mid s_t)
\Vert
\pi_F(\cdot\mid s_t)
\right).
\]

因此，在量化学生自己生成的 prefix 上最小化 token reverse-KL，不只是经验上的 KD loss，而是在硬件可部署量化流形上最小化 trajectory-level reverse-KL。

注意：rollout 采样通常 stop-gradient，实际训练属于 lagged approximate policy iteration/GKD，而不是对离散采样路径做无偏策略梯度。论文应对这一点如实表述，并为 lagged surrogate 给出稳定性条件，而不能声称每一步都是完整轨迹 KL 的精确梯度。

### 5.2 静态校准的 occupancy mismatch

teacher-forced/off-policy 校准控制的是固定分布 \(\mu\) 下的局部误差，但部署风险发生在 \(d_{\pi_\phi}\) 下。可建立形如：

\[
\mathcal R(\phi)
\le
\mathcal L_\mu(\phi)
+ H L_{\max}\,
\mathrm{TV}(d_{\pi_\phi},\mu)
\]

的上界。静态 block MSE 即使很低，也不能消除第二项；学生 rollout 令训练 occupancy 接近 \(d_{\pi_\phi}\)，直接针对 exposure bias。

### 5.3 从轨迹 KL 到任务行为差距

对有界序列 reward \(R\in[0,1]\)，由 Pinsker 不等式：

\[
\left|
\mathbb E_{P_\phi}R-
\mathbb E_{P_F}R
\right|
\le
\mathrm{TV}(P_\phi,P_F)
\le
\sqrt{\tfrac12
D_{\mathrm{KL}}(P_\phi\Vert P_F)}.
\]

这给出了“为什么降低 On-Policy trajectory KL 应该改善任务行为保持”的理论桥梁。它不保证每个 benchmark 单调改善，但比 layer MSE 与 accuracy 之间缺乏直接联系更强。

### 5.4 Fisher-adjoint 传播定价

局部 token divergence 可做二阶近似：

\[
D_t \approx \tfrac12\delta z_t^\top F_t\delta z_t,
\qquad
\delta z_t\approx\sum_l J_{l,t}e_{l,t},
\]

其中 \(F_t\) 是输出分布 Fisher，\(e_{l,t}\) 是第 \(l\) 个 block 的量化扰动，\(J_{l,t}\) 是该扰动到 logits 的 Jacobian。对应的 block 风险价格为：

\[
H_{l,t}=J_{l,t}^\top F_tJ_{l,t}.
\]

这样可把“某 token 的轨迹风险”沿网络传播回真正需要调整的 rounding/clip/scale，而不是只按层峰度或局部 MSE 调权。工程上可用低秩 VJP/JVP sketch 近似，不需要显式构造完整 Jacobian/Fisher。

## 6. 方法设计

### 6.1 参数空间

冻结所有浮点权重，仅优化：

\[
\phi=\{v,\alpha_{\min},\alpha_{\max},z,s\},
\]

其中 \(v\) 是 soft rounding latent，\(\alpha_{\min},\alpha_{\max}\) 是 clipping coefficients，\(z,s\) 是适用格式下的 zero-point/scale。若做 W4A4，再加入可折叠的 activation scale；主实验不引入 LoRA 或额外推理 adapter。

不建议最终只训练 scale/clip 而完全移除 rounding。FOCUS/PiSO 已把 scale-only 门槛抬得很高，W2/W3 下 rounding code 才是主要自由度。正确消融应包含 scale-only，并把 scale+rounding 作为主方法。

### 6.2 两时间尺度 policy iteration

外循环第 \(k\) 轮：

1. 用当前量化策略 \(\pi_{\phi_k}\) 从多域 prompts 生成短 rollout；
2. 将量化学生访问的 prefix 存入 fresh buffer，并与 anchor/replay buffer 混合；
3. 在相同 prefix 上查询浮点教师 logits；
4. 计算 token 风险、output Fisher/adjoint block price；
5. 在固定 rollout buffer 上更新若干步量化参数；
6. 当 occupancy drift 超阈值或达到固定间隔时刷新 rollout；
7. 重新物化标准低比特码与 scale，不保留训练辅助结构。

这不是 RL，也不是 On-Policy 预训练；它是“On-Policy 状态采集 + 教师监督的受约束量化参数投影”。

### 6.3 风险触发，而不是全 token 平均

裸 On-Policy 的空结果表明平均 KL 会把预算浪费在大量已经稳定的 token 上。定义 token 风险：

\[
r_t=
\operatorname{SoftOR}\left(
\widetilde D_t,
\widetilde H_t,
\widetilde M_t,
\widetilde T_t
\right),
\]

其中：

- \(D_t\)：FP/Quant 条件分布差异；
- \(H_t\)：学生高熵不确定性；
- \(M_t\)：教师 top-1 margin 低、或量化后 top-1 翻转的决策边界风险；
- \(T_t\)：低熵 token 的 tail-mass inflation，尤其关注数字、运算符、代码符号。

采用 top-risk sampling 或 CVaR 聚合，只对最危险的 token/prefix 分配主要计算。风险权重必须在 token/sample 梯度聚合之前进入 loss，不能在最终 scalar loss 上乘一个正数；否则在当前 momentum=0 的 SignSGD 下可能再次成为 no-op。

### 6.4 训练目标

推荐主目标：

\[
\begin{aligned}
\mathcal L(\phi)=
&\ \mathbb E_{\tau\sim\pi_{\phi_k}}
\sum_t r_t\,
D_{\mathrm{Band/RKL}}
(\pi_\phi(\cdot|s_t),\pi_F(\cdot|s_t))\\
&+\lambda_m\mathcal L_{\mathrm{margin/tail}}
+\lambda_a\mathcal L_{\mathrm{adjoint}}
+\lambda_b\mathcal L_{\mathrm{block}}\\
&+\lambda_c\mathcal R_{\mathrm{code}}
+\lambda_p\mathcal R_{\mathrm{policy}}.
\end{aligned}
\]

Band-RKL 可复用仓库实现，保留 teacher top-K 与 tail bucket，避免全词表开销。`block` loss 只作为稳定 warm start，不应再作为论文的主理论对象。

### 6.5 量化码信赖域

连续 scale 的微小变化可能让大量权重跨过舍入边界，所以只约束 \(\|\phi-\phi_k\|_2\) 不够。直接约束：

\[
C(\phi,\phi_k)
=
\frac{1}{N}
\sum_i
\mathbf 1[q_i(\phi)\neq q_i(\phi_k)]
\le \rho.
\]

训练时可用 soft code-flip surrogate，接受更新前再检查真实 flip rate；同时对 rollout policy KL 设置上限 \(\epsilon\)。该设计是量化场景相对通用 TrOPD 的关键独特性，也能缓解 SODA 动态重采样式的不稳定。

### 6.6 跨 block 更新

纯 greedy 单 block 优化无法协同修复误差。建议使用 2–4 block 滑动窗口：

- 参数 bank 存储每层 `value/min_scale/max_scale`；
- 保留或按需重载 FP master weights；
- wrapper 从 parameter bank warm-start；
- 每个窗口接受更新后再物化整数码；
- 高传播价格窗口获得更多 update budget。

这比整模型常驻可训练 wrapper 省显存，也比单 block 局部 MSE 更能体现序列级目标。

## 7. 相对各工作的明确创新点

| 对照 | 它做了什么 | OPQP 的不可替代差异 |
|---|---|---|
| SODA | 静态基础学生 response 作为 rejected，完整模型 SFT+DPO | 当前量化学生 prefix、FP logits、qparams-only、token risk、code trust region |
| GitHub On-Policy Quantization | W4 TorchAO QAT + LoRA，uniform generic KL | 冻结权重、W2/W3、风险触发、传播定价、码空间信赖域 |
| FOCUS/PiSO | 静态数据上的 scale/clipping 优化 | 部署 occupancy 与 trajectory projection，而不是 fixed-prefix reconstruction |
| QUASAR | 246M tokens、训练全部量化权重、diagonal weight saliency | 低维可部署 qparams、output Fisher-adjoint、显著更低成本 |
| ReQAT | 固定 reasoning traces 上的 entropy-aware 全模型 QAT | 量化学生自己访问的错误 prefix 与 tail/decision violation |
| SchurQuant | 静态 prefix 的离散优化和 top-1 mismatch weighting | 自回归 occupancy mismatch 理论和序列风险回传 |
| TrOPD/TIP | 通用模型的 On-Policy 蒸馏与 token 选择 | 受离散硬件量化流形约束的 policy projection 与 code flips |

可谨慎主张的论文贡献是：

1. 首个在冻结浮点权重、仅更新可部署量化参数的条件下，执行 student-occupancy policy projection 的 LLM 量化框架；
2. 轨迹 KL、occupancy mismatch 与量化流形约束的统一分析；
3. 面向离散量化码翻转的 On-Policy trust region；
4. 用 output Fisher-adjoint 将序列风险分配到 block quantization decisions；
5. 在远低于全 QAT 的训练参数、tokens 和 GPU-hours 下，显著恢复 W2/W3 或 W4A4 长轨迹能力。

在论文提交前仍需做完整 prior-art 检索，因此“首个”只能作为当前检索下的工作假设，不能现在写成确定事实。

## 8. 实验设计与“有效果”的判据

### 8.1 主实验定位

不要把 W4A16 作为唯一主场。W4 往往接近恢复上限，容易重现 On-Policy 空结果。建议：

- 主设置：W3A16、W2A16，group size 128；
- 次设置：W4A16，验证高精度 ceiling；
- 资源允许时：MXFP4/NVFP4 W4A4，测试 reasoning robustness；
- 模型：Qwen3-4B/8B、Llama3.1-8B；仓库连续性可保留 Qwen3.5-9B；
- 至少 3 个随机种子，统一 calibration token budget。

### 8.2 必须比较的基线

同预算 PTQ：

- RTN、GPTQ、AWQ；
- OmniQuant、AutoRound；
- 仓库当前 Band-RKL/LOQ/ALS；
- PiSO + GPTQ/Qronos；
- SchurQuant；
- TurboBoA；
- 格式适配且实现可得时加入 FOCUS、BATQuant、ICBQ。

训练型量化 Pareto：

- Standard QAT、LSQ；
- BitDistiller；
- QUASAR；
- reasoning 设置加入 ReQAT。

不能只报告 accuracy，还要同时报告：可训练参数比例、训练 tokens、教师前向 tokens、GPU-hours、峰值显存、部署额外参数/延迟。

### 8.3 评测协议

严格遵守仓库规则：

- PPL：sequence length = 2048，至少 WikiText2/C4；
- accuracy：ARC-Challenge、ARC-Easy、HellaSwag、LAMBADA、PIQA、WinoGrande；
- 额外建议：GSM8K、MATH-500、AIME、IFEval、MMLU；
- 生成诊断：trajectory KL、teacher top-1 agreement、tail-mass inflation、code-flip rate、错误首次出现位置和后续传播长度。

若比较 SODA，单独复现其 LMSYS/Dolly/Self-Instruct/Vicuna + GPT-4o judge 协议，不要与标准量化表混表。

### 8.4 必做消融

1. static prefix vs naive On-Policy vs risk-triggered On-Policy；
2. scale-only vs scale+clip vs scale+clip+rounding；
3. plain token KL vs margin/tail risk vs Fisher-adjoint；
4. entropy-only vs divergence-only vs二者 Soft-OR；
5. 无 trust region vs parameter L2 vs code-flip trust region；
6. fresh-only vs anchor-only vs fresh/replay mixture；
7. 单 block vs 2/4-block sliding window；
8. rollout 长度、刷新周期、risk-token 比例；
9. W4 vs W3 vs W2，以验证收益是否来自低比特 exposure shift。

### 8.5 分阶段 kill gates

为了做到“确实有效果”，不能先承诺结果，应以可证伪门槛快速淘汰无效设计。

阶段 0：实现与梯度有效性

- checkpoint fingerprint 必须证明 quantizer 参数真实变化；
- scale/clip 使用 Adam 或方向敏感的 preconditioner；
- token risk 必须在 reduce 前进入梯度；
- code-flip rate、trajectory KL 可稳定记录。

阶段 1：小模型 W3 smoke test

- Qwen3-0.6B/1.7B 或 4B，固定同样的 prompt/token budget；
- 同时跑 static、naive On-Policy、risk-triggered OPQP；
- 若 naive On-Policy 无效是预期结果；
- 若 risk-triggered OPQP 在 3 seeds 上仍不能同时改善 PPL 和六任务均值，则停止扩规模，先修目标而不是增加算力。

阶段 2：中模型跨域验证

- Qwen3-4B/8B + Llama3.1-8B，W3/W2；
- 相对 AutoRound/OmniQuant 的提升必须超过随机波动，使用 paired bootstrap 或均值超过 2 个标准误；
- 至少两个模型、两个位宽成立，才支持一般性主张。

阶段 3：QAT Pareto

- 与 QUASAR/BitDistiller 比准确率、tokens、GPU-hours；
- 现实目标：以低 1–2 个数量级的数据和不足 1% 的可训练变量，显著接近全 QAT；
- stretch goal：在 W2/W3 reasoning 或长轨迹任务上局部超过 QUASAR。

阶段 4：SODA 能力保持

- 对 SODA/full-distilled checkpoint 做 naive quantization、static qparam KD、OPQP；
- 若 OPQP 量化模型能以低位宽逼近 SODA-FP judge score，同时保持标准任务/PPL，才可以声称方法可与 SODA 组合并保持蒸馏能力。

## 9. 风险与预案

### 风险 1：FP 与 Quant 过于接近，On-Policy 分布差异很小

这正是公开 INT4 空结果的解释。预案是主攻 W2/W3 或 W4A4，并只选择 decision-boundary、tail-inflation、长推理 prefix，而不是均匀采样 W4 token。

### 风险 2：只训练 scale/clip 容量不足

主方法加入 rounding latent；scale-only 作为高效消融。若仍不足，可加入可折叠 affine transform，但不能引入部署 adapter 后仍声称零额外开销。

### 风险 3：On-Policy 更新造成离散 code 抖动

使用真实 code-flip acceptance test、policy KL 限制、anchor replay 和滞后刷新；不要每个 gradient step 都重新 rollout。

### 风险 4：Fisher/adjoint 成本过高

先用 margin/teacher-student logit gap 做廉价风险代理；只有 top-risk tokens/windows 做低秩 VJP/JVP sketch。若 adjoint 不带来显著收益，应删除该模块，保持主线简洁。

### 风险 5：方法变成模块堆叠

论文应围绕“quantization-manifold trajectory projection”一个优化问题展开。风险选择、码空间信赖域和 adjoint 都必须解释为这个受约束投影的求解器组成，而不是四个并列 tricks。

## 10. 推荐执行顺序

1. 先实现 qparam parameter bank、FP master/Quant student 双视图和 wrapper warm-start；
2. 用现有 JSONL loader 做 lagged rollout 外循环，复现 static vs naive On-Policy 空结果；
3. 加入 divergence/margin/tail 的 top-risk token 选择；
4. 加入真实 code-flip trust region；
5. 在 W3 小模型跑 3 seeds，通过 kill gate 后再加 Fisher-adjoint；
6. 扩到 Qwen3-4B/8B、Llama3.1-8B 的 W2/W3；
7. 最后做 QUASAR Pareto 和 SODA 能力保持实验。

这个顺序首先验证最关键的科学命题：“收益是否来自量化学生自身的危险状态，而不是更多校准 tokens”。如果该命题不成立，应尽早停止；如果成立，再投入跨层传播和大模型实验，成功概率与论文说服力都会更高。

## 11. 最终判断

用户提出的轻量 On-Policy 思路是值得做的，但必须升级为：

> **当前量化策略访问状态上的、风险触发且受离散码信赖域约束的 quantizer-only trajectory projection。**

它既不同于 SODA 的全参数黑盒 response preference training，也不同于 FOCUS/PiSO 的静态 scale optimization，更绕开了公开的 generic On-Policy INT4 空结果。理论上有 trajectory KL、occupancy mismatch、reward gap 和 Fisher-adjoint 四层支撑；方法上有 student rollout、危险 token、quantizer-only、code trust region；实验上有 W2/W3 与高成本 QAT 的清晰 Pareto 目标。

这条路线具备形成 ICLR 投稿的潜力，但“达到 ICLR”和“超过强基线”只能由严格实验决定。当前最正确的承诺不是保证结果，而是建立清晰的可证伪方法与 kill gates，尽快证明它是否真实有效。

## 参考文献与资料

1. [SODA: Semi On-Policy Black-Box Distillation for LLMs](https://arxiv.org/abs/2604.03873)
2. [FOCUS](https://arxiv.org/abs/2608.01847)
3. [QUASAR](https://arxiv.org/abs/2608.13966)
4. [ReQAT](https://arxiv.org/abs/2606.15682)
5. [CAT-Q](https://arxiv.org/abs/2606.26650)
6. [BATQuant](https://arxiv.org/abs/2603.16590)
7. [PiSO](https://arxiv.org/abs/2606.10890)
8. [SchurQuant](https://arxiv.org/abs/2608.15567)
9. [ICBQ](https://arxiv.org/abs/2608.09595)
10. [TurboBoA: Faster and Exact Attention-aware Quantization without Backpropagation](https://github.com/SamsungLabs/TurboBoA)
11. [TrOPD](https://arxiv.org/abs/2606.01249)
12. [TIP](https://arxiv.org/abs/2604.14084)
13. [On-Policy Quantization: a null result (GitHub)](https://github.com/tom-pollak/on-policy-quantization)
14. [OmniQuant](https://arxiv.org/abs/2308.13137)
15. [GKD: Generalized Knowledge Distillation for Auto-regressive Sequence Models](https://arxiv.org/abs/2306.13649)
