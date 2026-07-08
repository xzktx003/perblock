# 理论分析：基于 hidden-state 相似度的 Band-RKL 层选择

## 1. 动机：为何用激活相似度而非权重相似度

Band-RKL 损失的核心是把某一层的 hidden-state 经 RMSNorm + lm_head 投影到词表分布，
再与 FP 参考分布对齐。这一损失"奏效"的前提是：**该层 hidden-state 经 lm_head 投影后
得到的分布，与最后一层经同样投影得到的分布，在量化扰动下应当被同时约束**。

权重相似度衡量的是"参数空间中两层是否几何接近"，但 lm_head 是一个固定线性映射，
真正决定投影分布相似性的是**激活空间中两层 hidden-state 的方向是否一致**。
两层层权重相近但其输入分布差异巨大时，输出 hidden-state 可能方向迥异；
反之，权重不同但激活方向一致的两层，经同一 lm_head 投影后会得到相近的词表分布。
因此用 **post-residual hidden-state 的余弦相似度** 选层，与 Band-RKL 的作用机制更对齐。

## 2. 为何"post-residual"而非"attention/mlp 中间输出"

transformer block 的输出 = 输入 + 残差(attention + mlp)。
该 hidden-state 直接进入下一层，也是量化时 `current_output` / `output_q` 所衡量的对象，
更是 Band-RKL 中经 RMSNorm+lm_head 投影的输入。因此"求完 residual 后的 hidden-state"
恰好是 Band-RKL 损失所作用的对象，相似度度量与损失作用点严格一致。

## 3. 命题：hidden-state 相似度高 ⇒ Band-RKL 正则更有效

设第 $i$ 层 post-residual 输出为 $h_i \in \mathbb{R}^{d}$，最后一层为 $h_L$，
lm_head 权重为 $W \in \mathbb{R}^{V \times d}$，RMSNorm 为 $N(\cdot)$。
投影分布 $p_i = \mathrm{softmax}(N(h_i) W^\top / \tau)$。

若 $\cos(h_i, h_L) \to 1$（在 token 维度上平均），则 $h_i \approx \alpha h_L + \beta \mathbf{1}$
（方向一致）。RMSNorm 对幅度不敏感，故 $N(h_i) \approx N(h_L)$，
从而 $p_i \approx p_L$。此时对第 $i$ 层施加 Band-RKL（对齐 $p_i^{(q)}$ 与 $p_i^{(fp)}$）
与在最后一层施加 Band-RKL 在"约束方向"上高度协同：
量化扰动若使 $p_i$ 偏离 $p_i^{(fp)}$，由于 $p_i^{(fp)} \approx p_L^{(fp)}$，
该约束也间接稳定了最终预测分布的"上游表示"。

反之若 $\cos(h_i, h_L)$ 很低，$p_i$ 与 $p_L$ 几乎无关，对第 $i$ 层施加 Band-RKL
相当于在用一个与最终预测无关的分布做正则，收益有限甚至引入噪声。

## 4. 为何按校准集独立选层（calibration-adaptive）

hidden-state 相似度是激活统计量，依赖输入分布：
- pile-10k（通用英文）下，语义抽象在深层逐步形成，末尾几层 hidden-state 与最后一层接近；
- gsm8k（数学推理）下，中间层可能因链式推理而提前形成"答案方向"，相似度峰值可能前移；
- arabic（跨语言）下，语言无关的语义表示可能在不同深度形成。

固定选末尾两层（权重相似度版本的做法）无法捕捉这种分布依赖；
按校准集独立选 top-k，使 band 层真正"贴合当前校准分布下的语义汇聚点"，
这是本方法相对权重相似度版本的关键改进。

## 5. 与 LALW+ALS 的分工

- Band-RKL（band 层）：直接约束词表分布层面的一致性，面向"输出语义保真"，
  适合与最后一层语义接近的少数层。
- LALW+ALS（其余层）：按权重分布的 kurtosis / outlier 自适应选择 MSE/Huber 并加权，
  面向"逐层 hidden-state 数值保真"，适合大量结构异质的中间层。

两者互补：band 层少而精地保护"输出分布上游"，LALW+ALS 兜底其余层的数值误差，
避免对所有层一刀切地套用词表分布损失（那样对语义无关的层是噪声）。

## 6. 风险与边界

- 若某校准集下所有中间层 hidden-state 与最后一层都很接近（如极深模型），
  top-k 选择退化，退化为"末尾若干层都用 Band-RKL"，此时与固定选末尾层差异变小；
  此时 `sim_topk=2` 仍可控成本。
- hidden-state 相似度受 RMSNorm 后投影的 temperature 影响，但选层阶段只用原始余弦
  （不经过 lm_head），与量化时 Band-RKL 的 temperature 解耦，避免选层对超参过敏感。
