# GEP: Gradient-Entropy Product for Calibration Data Selection

## 1. Problem Statement

Given a pre-trained LLM $M$ with $L$ decoder layers, we want to find a calibration set
$\mathcal{C} = \{x_1, \ldots, x_N\}$ ($N=128$, sequence length $T=512$) such that
quantizing $M$ on $\mathcal{C}$ minimizes the expected task loss across diverse benchmarks.

**Goal**: A simple, model-adaptive, task-agnostic metric that can be computed online
during text generation and used to select high-quality calibration sequences.

---

## 2. Quantization Error Decomposition

For a linear layer $y = Wx$ with quantized weights $\hat{W} = W + \Delta W$:

$$\hat{y} - y = \Delta W \cdot x$$

The expected squared error over data distribution $\mathcal{D}$:

$$\mathbb{E}_{x \sim \mathcal{D}}[\|\Delta W \cdot x\|^2] = \text{tr}(\Delta W \cdot H \cdot \Delta W^\top)$$

where $H = \mathbb{E}[xx^\top]$ is the **second-moment matrix** (Hessian proxy).
Both GPTQ and AutoRound rely on estimating $H$ from the calibration set:

$$\hat{H} = \frac{1}{N}\sum_{i=1}^{N} x_i x_i^\top$$

**Key insight**: The quality of $\hat{H}$ determines quantization quality.

---

## 3. Fisher Information Interpretation

The next-token prediction loss gradient at layer $l$:

$$g_l(x) = \frac{\partial \mathcal{L}(x)}{\partial h_l}$$

where $h_l$ is the hidden state (residual stream) at layer $l$'s output.

The **Fisher information** at layer $l$ for sample $x$:

$$F_l(x) = g_l(x) \cdot g_l(x)^\top$$

Its trace gives the **gradient strength**:

$$s_l(x) = \|g_l(x)\|^2 = \text{tr}(F_l(x))$$

Samples with high $s_l$ provide more information about layer $l$'s weight sensitivity.
The total gradient strength across all layers:

$$S(x) = \sum_{l=1}^{L} s_l(x)$$

---

## 4. Why Strength Alone Is Insufficient

Consider two samples:
- **Sample A**: $s_1 = 100$, $s_2 = \ldots = s_L = 0$ (all information at layer 1)
- **Sample B**: $s_l = 10$ for all $l$ (uniform across layers)

Sample B (total $S = 10L$) may be less "strong" but is far more useful for calibration
because it helps estimate $\hat{H}_l$ well at **every** layer.

For a calibration set of $N$ samples, the Hessian estimation error at layer $l$ is
approximately $O(1/N_l^{\text{eff}})$ where $N_l^{\text{eff}}$ is the number of samples
with significant gradient response at layer $l$.

- **Concentrated samples**: Only a few layers have $N_l^{\text{eff}} \approx N$; others have $N_l^{\text{eff}} \ll N$.
- **Uniform samples**: All layers have $N_l^{\text{eff}} \approx N$.

The aggregate error is dominated by the **worst** layer:

$$\text{error}_{\text{total}} \propto \max_l \frac{1}{N_l^{\text{eff}}}$$

Therefore, **uniform layer coverage** is critical.

---

## 5. The GEP Metric

Define the layer-wise gradient distribution:

$$p_l(x) = \frac{s_l(x)}{S(x)}, \quad \sum_l p_l = 1$$

The **layer entropy**:

$$H(x) = -\sum_{l=1}^{L} p_l(x) \log p_l(x)$$

Normalized to $[0, 1]$:

$$H_{\text{norm}}(x) = \frac{H(x)}{\log L}$$

- $H_{\text{norm}} = 1$: gradient strength is perfectly uniform across all layers
- $H_{\text{norm}} = 0$: gradient is concentrated at a single layer

The **Gradient-Entropy Product (GEP)**:

$$\boxed{\text{GEP}(x) = \log(1 + S(x)) \times H_{\text{norm}}(x)}$$

**Properties**:
1. **Scale-invariant**: $\log(1+S)$ normalizes across model sizes (larger models have larger gradients)
2. **Depth-invariant**: $H_{\text{norm}}$ normalizes across different model depths
3. **Simple**: One forward + backward pass, no hyperparameters
4. **Interpretable**: Product of "how much information" × "how uniformly distributed"

---

## 6. Theoretical Guarantee (Informal)

**Claim**: Selecting calibration samples by maximizing GEP approximately minimizes
the worst-layer Hessian estimation error.

**Argument**:
1. High $\log(1+S)$ ensures each selected sample contributes significant signal to $\hat{H}$.
2. High $H_{\text{norm}}$ ensures that signal is spread uniformly, so no layer is under-represented.
3. The product is maximized only when BOTH conditions hold simultaneously.
4. Over $N$ such samples, every layer's $\hat{H}_l$ receives $\approx N$ effective samples of signal.
5. This minimizes $\max_l 1/N_l^{\text{eff}}$, hence minimizes worst-layer error.

**Cross-model generalization**: Since GEP uses the model's OWN gradients, it automatically
adapts to each model's layer-wise sensitivity pattern. Different architectures have
different gradient profiles, but GEP always selects samples that match that profile's
information needs.

---

## 7. Integration with Online Decoding

During autoregressive generation, we use GEP as a **chunk-wise selection criterion**:

```
For each calibration sequence:
  Initialize: prefix = [BOS]
  For each chunk (32 tokens):
    For attempt = 1, ..., K:
      Generate chunk via top-k/top-p sampling from model logits
      Compute GEP(prefix + chunk)
      Record as candidate
    Select candidate with highest GEP
    Append to prefix
  Save completed sequence
```

This naturally combines:
- **Model logits**: Determine token distribution (coherent text)
- **GEP metric**: Select among candidates (informative text)

The integration is lightweight: each chunk requires $K$ forward+backward passes
($K=2$–$3$), and all other computation reuses the model's existing infrastructure.

**Coherence filter**: We also enforce a minimum mean-logprob threshold ($\tau = -5.0$)
to reject degenerate sequences that have high GEP but are incoherent garbage.

---

## 8. Expected Advantages Over Prior Methods

| Property | existing_mix4 | self_guided | hybrid_rerank | **GEP (ours)** |
|----------|---------------|-------------|---------------|----------------|
| Model-adaptive | ✗ | Partial | ✓ | **✓** |
| Layer coverage | Random | Random | Partial | **Optimal** |
| Simplicity | N/A | Simple | Complex | **Simple** |
| Theory-grounded | ✗ | ✗ | ✗ | **✓** |
| Cross-model | By diversity | Varies | Varies | **By design** |

The GEP metric is the first to explicitly optimize for **both** gradient strength
(information content) **and** layer entropy (uniform coverage), with a clean
Fisher information theoretic foundation.
