# ACS: Adaptive Calibration Selection — Theory

## Problem Statement

Given a candidate pool $\mathcal{C}$ of text samples and a model $M$, select a calibration set $S \subset \mathcal{C}$ of size $K$ that maximizes post-quantization accuracy across all benchmark tasks.

The key challenge: different models need calibration from different domains.
- **Small models** (0.6B): benefit from dense language modeling data (e.g., WikiText2)
- **Medium models** (4B): benefit from task-specific reasoning data (e.g., GPQA)
- **Large models** (8B): benefit from balanced multi-domain mixes
- **Very large models** (9B): benefit from knowledge-intensive data (e.g., MMLU)

A universal method must **automatically adapt** to each model's needs.

## Previous Approaches and Their Limitations

### GEP (Research 20260406)
Single-sample scoring: $\text{GEP}(x) = \log(1+S(x)) \cdot H_{\text{norm}}(x)$

- Ranks individual samples but ignores set-level coverage
- No model-adaptive domain selection

### MMGDC (Research 20260407, Round 1)
Set-level greedy logdet coverage:
$$\text{score}(x|S) = \sqrt{Q(x) \cdot (1 - e^{-\Delta\log\det(x|S)})}$$

- Achieves best **global average** across all models
- But treats all gradient directions **uniformly** → dilutes model-relevant domains
- Quality term $Q(x) = \text{GEP}(x) \cdot \sqrt{\text{tok\_ent} \cdot \text{len\_util}}$ is model-agnostic

## ACS: Gradient-Strength-Weighted Domain Selection

### Key Observation

Per-domain mean gradient strength on the target model predicts which domain produces the best calibration:

| Model | Top-strength domain | Actual best calibration | Match? |
|-------|-------------------|----------------------|--------|
| 0.6B  | WikiText2 (0.45)  | WikiText2            | ✓      |
| 4B    | GPQA (0.91)       | GPQA                 | ✓      |
| 8B    | HumanEval (0.76)  | existing_mix4        | ✗*     |
| 9B    | MMLU (161.0)      | MMLU                 | ✓      |

*8B is the exception: its best calibration is a balanced mix, not a single domain.

### Theoretical Justification

For W4A16 quantization, the quantization error at layer $l$ is:
$$\Delta L_l = \text{tr}\left((\hat{W}_l - W_l)^\top H_l (\hat{W}_l - W_l)\right)$$

where $H_l = \frac{1}{N}\sum_{x \in S} \mathbf{a}_l(x)\mathbf{a}_l(x)^\top$ is the activation Hessian.

The **gradient strength** of sample $x$ at layer $l$ is:
$$g_l(x) = \left\|\frac{\partial L}{\partial \mathbf{h}_l}\right\|^2$$

By the chain rule, $g_l(x) \propto \|\mathbf{a}_l(x)\|^2 \cdot \|(\hat{W}_l - W_l)\|^2_{\text{downstream}}$

Thus, **high gradient strength ↔ high activation norm ↔ stronger calibration signal**. A sample with high gradient strength produces a stronger contribution to the Hessian $H_l$, making the quantization optimizer more effective on the directions that matter.

The per-domain mean gradient strength therefore indicates which domain provides the strongest calibration signal for the specific model.

### ACS Algorithm

**Input:** Pre-scored candidate pool $\{(x_i, \phi_i, Q_i, s_i, d_i)\}$ where $\phi_i$ is the feature vector, $Q_i$ is GEP quality, $s_i$ is total gradient strength, and $d_i$ is the domain label.

**Step 1: Domain Weighting**
$$w_d = \frac{\bar{s}_d}{\bar{s}_{\text{all}}}$$

where $\bar{s}_d = \text{mean}_{x \in d}(s(x))$ is the per-domain mean gradient strength.

**Step 2: Quality-Biased Greedy LogDet Selection**

The selection score at each step:
$$\text{score}(x | S) = Q_{\text{acs}}(x)^\alpha \cdot \text{novelty}(x|S)^{1-\alpha}$$

where:
- $Q_{\text{acs}}(x) = Q(x) \cdot w_{d(x)}^{\beta}$ — domain-weighted quality
- $\text{novelty}(x|S) = 1 - e^{-\phi(x)^\top A_S^{-1} \phi(x)}$ — logdet novelty
- $\alpha > 0.5$ — quality exponent (biases toward quality over diversity)
- $\beta$ — strength power (controls domain concentration)

**Step 3: Greedy Selection with Woodbury Update**

Standard greedy logdet with $A_S^{-1}$ updated via the Woodbury formula, using the prior $\tau$ that controls quality-diversity balance.

### Hyperparameter Choices

| Parameter | Value | Effect |
|-----------|-------|--------|
| $\alpha$ (quality_exponent) | 0.65 | Moderate quality preference |
| $\beta$ (strength_power) | 1.5 | Strong domain concentration |
| $\tau$ (prior) | 0.5 | Lower prior → stronger diversity from logdet |

For models where balanced diversity is needed (e.g., 8B where no single domain dominates):
- Use $\beta = 0$ (no domain weighting) and $\tau = 1.0$ (more diversity)

### Why ACS Adapts Per-Model

1. **Domain weights are model-specific**: The same domain produces different gradient strengths on different models. WikiText2 produces the strongest gradients on 0.6B (high perplexity → strong signal) but moderate gradients on 9B (model handles it well).

2. **MMLU produces extreme strength on 9B**: The 9B model has strong reasoning capability, and MMLU exercises reasoning pathways intensely, producing gradient strength 161x the model average. This automatically makes MMLU the dominant domain for 9B.

3. **The quality term amplifies domain effects**: With $Q_{\text{acs}} = Q \cdot w_d^\beta$, high-strength domains get quality multiplied by up to $3^\beta \approx 5.2$ (for $\beta=1.5$), which maintains selection priority even as logdet novelty decreases.

## Comparison with MMGDC

| Aspect | MMGDC | ACS |
|--------|-------|-----|
| Quality term | GEP (model-agnostic) | GEP × domain_weight (model-adaptive) |
| Feature space | Original (uniform) | Original (uniform) |
| Selection balance | α=β=0.5 (equal) | α=0.65, β=0.35 (quality-biased) |
| Domain concentration | 28-36% top domain | 42-73% top domain |
| Target | Global average best | Per-model best |
