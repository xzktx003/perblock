# QDQ-manifold quantizer optimization

This directory contains the repository's current low-bit research line. The
main candidate freezes every full-precision model weight and trains only
AutoRound's deployable rounding, clipping, and scale variables. The exported
checkpoint remains an ordinary packed quantized model: no adapter and no extra
inference parameter is retained.

## Current method

`quantize_consumer_projected.py --mode loq` combines three pieces:

1. Robust Huber response reconstruction on intermediate Transformer blocks.
2. Band-RKL/forward-KL vocabulary supervision on the terminal block.
3. A sampled trust-region projection in deployable QDQ geometry. After every
   optimizer step, quantizer parameters are projected along the RTN-anchor to
   candidate segment so that

   `||Q_phi(W)-Q_0(W)||_H^2 / ||W-Q_0(W)||_H^2 <= delta`

   on a deterministic hash-stratified sample. `H=I` is the validated weight
   metric. `--qdq-metric response_diag` uses `H_jj=sum_t x_tj^2` to approximate
   expected layer-response displacement. It is a completed negative ablation:
   PPL 12.4968 is better than standard MSE 15.8988, but worse than the simpler
   weight metric 12.2790, so it is not part of the main method.

An experimental terminal extension, enabled with `--lambda-margin > 0`, adds
a teacher top-1 log-probability-gap hinge. The competing token is selected
from the quantized policy itself, and inverse-gap weighting emphasizes fragile
teacher decisions. It is designed to address the observed W4 gap between
better PPL and mixed accuracy. The preregistered W4 screen rejected both
`lambda=0.05` and `0.10`: alignment and margin violation improved, but
validation PPL regressed by 0.47% and 0.82%, exceeding the 0.2% allowance.
The extension is therefore retained as a negative Pareto ablation and is not
part of the current main method.

The `delta` value is an optimization-time sampled budget, not an exact global
bound. Always pair it with `audit_packed_qdq.py` when making deployment-wide
claims. The audit handles densely packed 3-bit codes, including values that
cross int32 word boundaries.

## Reproduce a paired W3 experiment

The runner quantizes and evaluates both the candidate and repository-standard
MSE baseline on the same GPU:

```bash
bash code/research_propagation/run_paired_w3_qdq_20260822.sh \
  /data01/datasets/Qwen3-4B-Instruct-2507 qwen3_4b_instruct 7 42
```

Arguments are `MODEL_PATH MODEL_TAG GPU_ID SEED [BITS] [RUN_ID]`. The default
is W3A16, group size 128, 16 calibration samples of length 512, 30 iterations,
and full WikiText-2 PPL at sequence length 2048.

This 16x512x30 protocol is a low-cost paired screen, not the repository's
best-recipe claim. In particular, it must not be compared with a published or
repository result produced with a larger calibration budget. Formal W4 and W2
comparisons use the guarded fair-budget runner:

```bash
# Established local W4 research protocol: 128x512, 200 iterations.
bash code/research_propagation/run_paired_fair_budget_qdq_20260822.sh \
  /data01/datasets/Qwen3-4B-Instruct-2507 qwen3_4b_instruct 7 42 4 standard

# Repository-recommended W2 AutoRound-Best budget: 512x2048, 1000 iterations.
bash code/research_propagation/run_paired_fair_budget_qdq_20260822.sh \
  /data01/datasets/Qwen3-4B-Instruct-2507 qwen3_4b_instruct 7 42 2 best
```

The local W4 reports use 128x512x200, whereas the generic AutoRound CLI preset
documented in `code/docs/step_by_step_CN.md` uses 128x2048x200. We use the
former for direct continuity with the repository's existing W4 tables and
record that distinction explicitly. The W2 arm follows the documented
AutoRound-Best 512x2048x1000 budget. The runner refuses `W2 + standard` and
`W4 + best` so that a cheap stress-test
baseline cannot accidentally be presented as the canonical repository recipe.
Both arms reuse the same model, Pile-10k source, bit width, group size, seed,
calibration budget, and WikiText-2 sequence-length-2048 evaluator. Candidate
acceptance is based on the WikiText-2 validation split; the test split is
reserved for the frozen reporting configuration. W4 keeps `alg_ext` disabled
to match the established local recipe, while W2/W3 enable the extension that
is intended for lower bit widths.

Every learned checkpoint is additionally subject to a repository-anchor
non-regression gate. `safe_select_quantized_model.py` reads only validation
PPL and teacher-alignment artifacts and accepts a candidate only when all five
configured PPL, top-1, fragile-decision, confident-flip, and margin-violation
checks pass. If any check fails, its decision manifest selects the repository
checkpoint. Test PPL and the six downstream tasks are never inputs to model
selection.

## Current verified evidence

- Qwen3-4B-Instruct W3 mechanism intervention, seed 42: with the model,
  calibration tokens, budget, and routed loss held fixed, removing only QDQ
  worsens PPL to `18.5867` and macro accuracy to `60.64%`; restoring QDQ
  reaches `12.2790` and `64.28%`. This causal ablation, rather than repeated
  seeds, is the primary stability evidence.
- Qwen3-8B W3 seed 42: standard MSE `14.4936`, candidate `11.5097`, a 20.59%
  reduction. On the six required tasks, macro accuracy rises from `65.27%`
  to `67.49%` (`+2.22` points; `5/0/1` wins/ties/losses). The sole loss is
  ARC-Easy (`-3.16` points), so this is scale-transfer evidence rather than a
  claim of per-task monotonicity.
- Meta-Llama-3-8B W3 cross-architecture factorial: the strongest repository
  anchor (standard wrapper + MSE) has validation/test PPL `19.8513/18.6878`,
  while imatrix/WrapperV2 + routed LOQ + QDQ reaches `8.3699/8.1407`
  (`-56.44%` test). Six-task macro rises from `54.56%` to `68.73%`
  (`+14.17` points; `6/0/0`). The full 2x2 PPL table shows strong
  initializer--objective interaction: LOQ+QDQ without the imatrix wrapper and
  MSE with it both fail, so this is not an additive component claim.
- Qwen3-4B-Instruct W2 full-budget counter-regime: under the
  repository-recommended 512x2048x1000 AutoRound-Best budget, standard MSE
  reaches validation/test PPL `30.0332/28.9316`, while the candidate reaches
  `39.0681/37.7918` and is rejected. The earlier 16x512x30 stress test
  (`281.0858` vs. `49.6106`) measured faster convergence against a severely
  under-optimized MSE arm and must not be presented as a strong-baseline win.
- Qwen3-4B-Instruct W3 same-token GPTQModel 7.0 strong baseline: GPTQ
  `12.9724`, candidate `12.2790`, a 5.35% reduction. The GPTQ checkpoint was
  evaluated with its native TorchLinear loader. On the same six required
  tasks, GPTQ macro is `60.92%` and the candidate is `64.28%` (`+3.36`
  points), again with a `6/0/0` win/tie/loss record.
- Qwen3-4B-Instruct W3 six required tasks, seed 42: repository AutoRound/MSE
  macro `61.15%`, candidate `64.28%` (`+3.13` points), with a `6/0/0`
  win/tie/loss record. Task deltas are ARC-C `+2.73`, ARC-E `+0.84`,
  HellaSwag `+3.50`, LAMBADA `+7.24`, PIQA `+1.09`, and WinoGrande `+3.39`
  percentage points.
- Qwen3-4B-Instruct W3 full GSM8K CoT: flexible exact match rises from
  `58.61%` to `71.80%` (`+13.19` points, `+22.51%` relative), while strict
  exact match rises from `62.24%` to `68.92%` (`+6.67` points). Both arms
  cover all 1,319 examples with the same lm-eval generation protocol.
- W3 causal ablation: removing QDQ while retaining the same routed losses
  degrades PPL to `18.5867` and six-task macro to `60.64%`, below repository
  MSE (`15.8988`, `61.15%`). Restoring QDQ reaches `12.2790`, `64.28%`, a
  `+3.64`-point macro gain with `5/0/1` wins/ties/losses versus the
  unconstrained routed objective. QDQ is therefore necessary in the W3
  regime rather than a decorative regularizer.
- Qwen3-4B-Instruct W4 under the repository's 128x512x200 protocol: the
  recipe-compatible candidate improves validation PPL from `11.0174` to
  `10.8080` and frozen test PPL from `10.5478` to `10.3375` (`-1.99%`). An
  earlier candidate that incorrectly enabled the INT2/3-oriented `alg_ext`
  failed the safety gate at `10.5755` and is retained as a negative
  interaction ablation. Budgets 0.02/0.05/0.10 produced byte-identical packed
  checkpoints because QDQ projection activated only 2 times in 50,400 checks;
  W4 therefore measures the routed loss contribution, while W3 supplies the
  causal evidence that QDQ prevents unconstrained degradation.
- W4 downstream accuracy is intentionally reported as mixed rather than
  hidden: repository MSE reaches `68.61%` six-task macro and the no-margin
  candidate reaches `68.44%` (`-0.17` point; `3/0/3`). Its validation PPL and
  top-1 agreement improve, but mean decision-margin violation increases from
  `0.2572` to `0.2622`. Under the strict repository-anchor gate the candidate
  is rejected and the original checkpoint is selected. This prevents a
  PPL-only gain from replacing a stronger downstream model.
- Exact Qwen3-4B seed-42 audit: 252 tensors, 3.633B codes, 1.1618% code flips,
  global QDQ displacement ratio 0.11818. Candidate ordinary reconstruction SSE
  is slightly worse than the zero-displacement anchor while PPL is better,
  ruling out simple MSE or anchor reversion.
- Unit tests: `pytest -q code/research_propagation/tests`.

Machine-readable state is in `results/iclr_evidence_manifest.json`. The strict
ICLR evidence gate checks cross-architecture, fair-budget W2, reasoning,
deployment-mechanism, safety, and versioned paper-source artifacts:

```bash
bash code/research_propagation/critic_gate.sh
```

## Negative evidence retained for the paper

Earlier diagonal Fisher, low-rank propagation sketches, trajectory-conditioned
adjoints, multi-block windows, output/qparam gradient projection, simple depth
heuristics, and code-flip-only trust regions failed on real Qwen3-4B W2. Their
code and results are retained as falsified ablations; they are not components
of the current main claim. Do not use `/data01/datasets/Qwen3-4B` as 4B
evidence because its local configuration duplicates the 0.6B model. Use
`/data01/datasets/Qwen3-4B-Instruct-2507`.
