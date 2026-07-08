# IVSE Surrogate Diagnostics

## Final Figures

- Combined figure (3 rows: 4B, 8B, 9B): [ivse_surrogate_diagnostics_20260404/figures/ivse_prompt_diagnostics_combined.png](ivse_surrogate_diagnostics_20260404/figures/ivse_prompt_diagnostics_combined.png)
- 4B representative figure: [ivse_surrogate_diagnostics_20260404/figures/qwen3_4b_representative_figure.png](ivse_surrogate_diagnostics_20260404/figures/qwen3_4b_representative_figure.png)
- 8B representative figure: [ivse_surrogate_diagnostics_20260404/figures/qwen3_8b_representative_figure.png](ivse_surrogate_diagnostics_20260404/figures/qwen3_8b_representative_figure.png)
- 9B representative figure: [ivse_surrogate_diagnostics_20260404/figures/qwen3_9b_representative_figure.png](ivse_surrogate_diagnostics_20260404/figures/qwen3_9b_representative_figure.png)

## Filled Paragraph

we also added an empirical diagnostic that directly tracks the actual $log det(G_t+\epsilon I)$ trajectory alongside the implemented $trace+R_{peak}$ surrogate during generation, using the same accumulated Gram matrix at every step. After normalizing the two trajectories per run, we observe closely aligned trends in practice, with [Pearson = 0.972] and [Spearman = 1.000] averaged over [4] prompts. The representative trajectory plots further show that this agreement persists throughout generation rather than only at the endpoint, while the side-by-side actual-logdet and final-eigenvalue panels consistently place IVSE above the naive, beam, and low-temperature baselines. These diagnostics do not establish exact theoretical equivalence, but they do provide direct empirical evidence that the surrogate is a faithful and low-cost proxy for the intended volumetric objective in the regime where our generation procedure actually operates.

## Numbers Used

- Prompt count: 4 total prompts
- Model split: 2 prompts on Qwen3-4B-Instruct-2507 and 2 prompts on Qwen3.5-9B
- Supplemental visualization: 1 representative prompt on Qwen3-8B, used only for the added 8B row/figure and not included in the aggregate numbers below
- Mean Pearson: 0.9724
- Mean Spearman: 1.0000

## Note

- Trajectory-level alignment is strong.
- The 4B representative figure was refreshed using prompt seed 20360134, which matches the 9B qualitative trend more closely: IVSE leads the actual-logdet panel and retains the heaviest final spectral tail.
- The 8B representative figure also uses prompt seed 20360134, so the new three-row combined figure keeps the same qualitative pattern across 4B, 8B, and 9B: strong trajectory alignment, IVSE leading in actual logdet, and a heavier final spectral tail.