# Intrinsic-Anchor Guided Self-Generation

## Goal

We want a reference-free metric that can guide online decoding toward calibration samples whose quantization behavior matches the best existing calibration sets on Qwen3-8B under the 128x512 AutoRound regime.

## Anchor Construction From Parameter Distribution

The metric starts from the model itself instead of any external text corpus.

For each decoder block and each of the seven linear projections

- q_proj
- k_proj
- v_proj
- o_proj
- gate_proj
- up_proj
- down_proj

we estimate a hidden-axis quantization-risk profile from the floating-point weight tensor. The estimator uses quantization-noise scale under the target AutoRound setting with group size 128 and 4-bit weights. Each block is therefore mapped to a structured intrinsic anchor vector with the same layout as the gradient block profile used in the 20260424 study.

Let the intrinsic anchor of block b be A_b and the sample-induced gradient profile be G_b.

## Why Overlap Beats Mean Cosine

The 20260506 pilot invalidated the naive hypothesis that a good sample should align with the intrinsic anchor by global cosine alone.

The better signal is dominant-channel preservation:

- a good sample should activate the same high-risk channels that dominate the intrinsic anchor
- block-level strength allocation should remain consistent with the anchor
- long enough samples should not be over-penalized, but clearly under-length samples should be suppressed

This is consistent with the 20260413 conclusion that, in the 128-sample regime, reducing bias is more important than maximizing broad coverage.

## Final Metric

For a sample x we compute

- intrinsic_weighted_topk_overlap(x)
- intrinsic_block_strength_cosine(x)
- under-length gate(x)

and define

$$
\text{intrinsic_anchor_score}(x)
= \text{intrinsic_weighted_topk_overlap}(x)
\times \text{intrinsic_block_strength_cosine}(x)
\times \text{length_gate}(x)
$$

where

$$
\text{length_gate}(x)=
\begin{cases}
1, & u(x) \ge 0.625 \\
\sqrt{u(x)/0.625}, & u(x) < 0.625
\end{cases}
$$

and $u(x)$ is length utilization relative to 512 tokens.

The gate only penalizes clearly short samples. This avoids the failure mode of linear length penalties that down-rank already strong long-form samples.

## Online Beam Search

Generation uses chunk-wise online beam search rather than one-shot sampling.

At each round:

1. Expand each live beam with top-k next-token branches.
2. Greedily complete the rest of the chunk.
3. Score every completed branch with intrinsic_anchor_score.
4. Keep the top beams and repeat.

This makes the metric part of decoding itself rather than a post-hoc reranker.

## Why This Should Help Quantization

The intrinsic anchor approximates where quantization noise is most likely to matter before any calibration text is seen. The best calibration samples should therefore be those that preserve high-risk channel ordering and block-strength allocation when gradients are measured on the floating-point model.

This directly targets the bias-dominant failure mode observed in earlier studies:

- wrong dominant channels produce the wrong update emphasis during quantization calibration
- broad but smooth samples can look globally similar while missing the critical channels
- top-k overlap is a better surrogate for keeping the right channels dominant

## Validation Criterion

Before any full experiment, the metric must reproduce the known ordering from the 20260424 stratified subsets.

The locked pilot result used for this experiment is:

- Pearson correlation between intrinsic_anchor_score and the 20260424 reference score: about 0.842
- Spearman correlation: about 0.837
- both GSM8K and WebFine-Edu recover high > mid > low

That validation is the gating condition for running the full 128-sample self-generation experiment.
