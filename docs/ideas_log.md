# 研究 idea 记录

## 2026-07-14：LALR 替代 loss-scalar LALW

| 项 | 内容 |
|---|---|
| idea | 将 layer difficulty 的 `alpha_weight` 从 loss scalar 改为 learning-rate scalar，即 LALR |
| 动机 | P0 证明当前 loss-scalar LALW 在 SignSGD 下是 no-op；lr scalar 能改变 SignSGD 步长，从而真实改变 checkpoint |
| 预期效果 | 保留层难度自适应动机，同时避免 `sign(alpha * grad) = sign(grad)` 导致的无效实现 |
| 当前状态 | P5 完整 7-task 已完成并失败；LALR+ALS rho_mix 0.5 均值 0.6404，低于 ALS 0.6428 和 LALW+ALS 0.6450；LALR 不应作为当前论文主方法 |
| 已有证据 | P1 tiny checkpoint diff 显示 LALR 相对 alpha=1 baseline 有 112/903 个 tensor 不同，非零差异元素 164,072,128；P2/P3 Arabic smoke3 显示 `lalr_als_arabic` `[0.25,4.0]` 均值 0.5826；P4-a raw `[0.5,2.0]` 提升到 0.5860，超过 `lalw_als_arabic` 0.5853，但仍低于 `als_arabic` 0.5888；P4-b `[0.25,2.0]` 为 0.5820，P4-c sqrt `[0.5,2.0]` 为 0.5824，P4-d rho_mix 0.25 `[0.5,2.0]` 为 0.5824，均失败；P4-e rho_mix 0.5 `[0.5,2.0]` 达到 smoke3 0.5899，超过 `als_arabic` 0.5888；P5 fallback 在 AGIEval/MMLU/GSM8K/ARC-C/MathQA 上均值 0.6393，相对 `als_arabic` 同口径 +0.0019，相对历史 `lalw_als_arabic` 同口径 +0.0013 |
| 下一步 | 将 LALR 写为机制修正和负结果；主线转向 ALS/LOQ/Band-RKL 等更稳定方向，或重新设计带任务/层级约束的新 LALR 后另起实验计划 |
