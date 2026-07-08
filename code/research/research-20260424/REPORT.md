# Qwen3-8B per-block 梯度相似度校准实验报告

## 1. 实验目标
- 用 WikiText2 作为参考集，在 Qwen3-8B 上统计每个 decoder block 的 7 个 linear weight 梯度。
- 每个 linear 先沿非 hidden 维做 mean(abs(grad))，得到一个 hidden-size 向量，再把 q/k/v/o/gate/up/down 七段直接 concat，形成 block 级梯度向量。
- 分别在 GSM8K 和 WebFine-Edu 候选池里逐条打分，按照和 WikiText2 的 weighted mean block cosine 排序，独立切出 high / mid / low 三个 128 样本校准集。
- 对 7 个校准集统一做 AutoRound W4A16 量化，并在更完整的本地 + 外部测试集上比较它们和 WikiText2 的一致性。

## 2. 实验设置
- 模型：/data01/home/chenzx/model/Qwen3-8B
- 参考集：research/research-20260406/data/processed_calib/wikitext2_128x512.jsonl，参考样本数 128
- block 向量定义：7 个 linear 按 q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj 排列，每段长度 4096，最终每个 block 向量维度 28672
- 量化：AutoRound W4A16, seqlen=512, nsamples=128, iters=200, batch_size=8, concat=true
- 设备：梯度筛样、量化与本地评测沿用此前在当前服务器 GPU 4 上串行生成的结果；本次续跑将剩余外部评测收尾切到 GPU 7 完成，最终汇总基于这些已有产物生成，除 GPU 4 / GPU 7 外未触碰其他卡。
- 本地测试集：arc_challenge, boolq, gpqa_diamond_0_shot, gsm8k, hellaswag, mathqa, medmcqa, mmlu, piqa
- 外部测试集：arc_easy, pubmedqa, medqa, ceval_computer_network, ceval_college_physics, cmmlu_astronomy, cmmlu_machine_learning, humaneval

## 3. 校准集概览
| Subset | Source | Samples | Mean Cosine | Mean Words | Mean Digits | JSD to WikiText2 |
| --- | --- | --- | --- | --- | --- | --- |
| WikiText2 | wikitext2 | 128 | - | 366.8906 | 34.7969 | 0.0000 |
| GSM8K-High | gsm8k | 128 | 0.9664 | 161.0859 | 83.1250 | 0.7157 |
| GSM8K-Mid | gsm8k | 128 | 0.9499 | 102.4141 | 48.6562 | 0.7639 |
| GSM8K-Low | gsm8k | 128 | 0.9244 | 76.9375 | 38.9609 | 0.7840 |
| WebFine-Edu-High | webfine_edu | 128 | 0.9816 | 939.6641 | 63.4688 | 0.3972 |
| WebFine-Edu-Mid | webfine_edu | 128 | 0.9719 | 619.1797 | 33.2422 | 0.4370 |
| WebFine-Edu-Low | webfine_edu | 128 | 0.9428 | 332.4688 | 30.0312 | 0.5356 |

## 4. 本地扩展测试集逐任务结果
| Task | FP | WikiText2 | GSM8K-High | GSM8K-Mid | GSM8K-Low | WebFine-Edu-High | WebFine-Edu-Mid | WebFine-Edu-Low | Best Quant |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| arc_challenge | 0.8800 | 0.9000 | 0.8850 | 0.8800 | 0.8900 | 0.9150 | 0.8900 | 0.8900 | WebFine-Edu-High (0.9150) |
| boolq | 0.8900 | 0.8950 | 0.9050 | 0.9150 | 0.8900 | 0.9100 | 0.9150 | 0.9000 | GSM8K-Mid (0.9150) |
| gpqa_diamond_0_shot | 0.2677 | 0.3081 | 0.3081 | 0.2980 | 0.3485 | 0.2929 | 0.2980 | 0.3081 | GSM8K-Low (0.3485) |
| gsm8k | 0.2100 | 0.2250 | 0.2500 | 0.2700 | 0.3450 | 0.2650 | 0.2650 | 0.2100 | GSM8K-Low (0.3450) |
| hellaswag | 0.6450 | 0.6200 | 0.6300 | 0.6050 | 0.6150 | 0.6150 | 0.6150 | 0.6300 | GSM8K-High (0.6300) |
| mathqa | 0.4450 | 0.4200 | 0.4400 | 0.3900 | 0.4300 | 0.3850 | 0.4000 | 0.4150 | GSM8K-High (0.4400) |
| medmcqa | 0.5850 | 0.5700 | 0.5750 | 0.5850 | 0.5650 | 0.6000 | 0.5900 | 0.5800 | WebFine-Edu-High (0.6000) |
| mmlu | 0.7450 | 0.7250 | 0.7050 | 0.6950 | 0.6850 | 0.7300 | 0.6800 | 0.7200 | WebFine-Edu-High (0.7300) |
| piqa | 0.8650 | 0.8850 | 0.8600 | 0.8600 | 0.8450 | 0.8900 | 0.8800 | 0.8800 | WebFine-Edu-High (0.8900) |
| overall_mean | 0.6147 | 0.6165 | 0.6176 | 0.6109 | 0.6237 | 0.6225 | 0.6148 | 0.6148 | GSM8K-Low (0.6237) |

## 5. 外部测试集逐任务结果
| Task | FP | WikiText2 | GSM8K-High | GSM8K-Mid | GSM8K-Low | WebFine-Edu-High | WebFine-Edu-Mid | WebFine-Edu-Low | Best Quant |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| arc_easy | 0.9719 | 0.9632 | 0.9579 | 0.9684 | 0.9684 | 0.9684 | 0.9649 | 0.9649 | GSM8K-Mid (0.9684) |
| pubmedqa | 0.6560 | 0.6000 | 0.5700 | 0.6160 | 0.4880 | 0.5980 | 0.6260 | 0.6360 | WebFine-Edu-Low (0.6360) |
| medqa | 0.6449 | 0.6449 | 0.6332 | 0.6386 | 0.6324 | 0.6253 | 0.6269 | 0.6363 | WikiText2 (0.6449) |
| ceval_computer_network | 0.6842 | 0.6842 | 0.6316 | 0.6842 | 0.6842 | 0.6842 | 0.6316 | 0.6316 | WikiText2 (0.6842) |
| ceval_college_physics | 0.7368 | 0.7368 | 0.7368 | 0.6842 | 0.6316 | 0.7368 | 0.6842 | 0.6842 | WikiText2 (0.7368) |
| cmmlu_astronomy | 0.5212 | 0.5091 | 0.4848 | 0.5273 | 0.5152 | 0.5455 | 0.5152 | 0.4970 | WebFine-Edu-High (0.5455) |
| cmmlu_machine_learning | 0.7131 | 0.7377 | 0.7213 | 0.6885 | 0.6967 | 0.7049 | 0.6885 | 0.7213 | WikiText2 (0.7377) |
| humaneval | 0.6341 | 0.6829 | 0.5793 | 0.5854 | 0.6829 | 0.6280 | 0.6037 | 0.5915 | WikiText2 (0.6829) |
| overall_mean | 0.6953 | 0.6949 | 0.6644 | 0.6741 | 0.6624 | 0.6864 | 0.6676 | 0.6703 | WikiText2 (0.6949) |

## 6. 全部任务综合结果
| Model | Tasks | Combined Mean | Delta vs WikiText2 | Mean Abs Gap vs WikiText2 |
| --- | --- | --- | --- | --- |
| FP | 17 | 0.6527 | -0.0007 | 0.0197 |
| WikiText2 | 17 | 0.6533 | 0.0000 | 0.0000 |
| GSM8K-High | 17 | 0.6396 | -0.0138 | 0.0220 |
| GSM8K-Mid | 17 | 0.6406 | -0.0127 | 0.0268 |
| GSM8K-Low | 17 | 0.6419 | -0.0114 | 0.0328 |
| WebFine-Edu-High | 17 | 0.6526 | -0.0008 | 0.0186 |
| WebFine-Edu-Mid | 17 | 0.6396 | -0.0137 | 0.0271 |
| WebFine-Edu-Low | 17 | 0.6409 | -0.0124 | 0.0198 |

## 7. GSM8K 梯度相似度分析
![GSM8K weighted cosine 直方图](figures/gsm8k_weighted_cosine_histogram.png)

![GSM8K bucket x block cosine 热力图](figures/gsm8k_bucket_block_cosine_heatmap.png)

![GSM8K block x 7-linear 强度示例](figures/gsm8k_block_linear_strength_examples.png)

| Subset | Combined Mean | Delta vs WikiText2 | Mean Abs Gap vs WikiText2 |
| --- | --- | --- | --- |
| GSM8K-High | 0.6396 | -0.0138 | 0.0220 |
| GSM8K-Mid | 0.6406 | -0.0127 | 0.0268 |
| GSM8K-Low | 0.6419 | -0.0114 | 0.0328 |

- gsm8k 候选池一共打分 7473 条样本。按 blockwise weighted cosine 分桶后，high / mid / low 的均值分别是 0.9664 / 0.9499 / 0.9244。
- 从量化结果看，和 WikiText2 最接近的是 GSM8K-High，它的 Mean Abs Gap vs WikiText2 为 0.0220。如果这个桶同时就是 high，说明 blockwise 梯度相似度对该源域具备直接筛选价值。
- 单看综合均值，这个源域里最好的量化子集是 GSM8K-Low，Combined Mean 为 0.6419。这和“最像 WikiText2”不一定是同一个目标，报告里两者都保留。
- 文本统计上，和 WikiText2 词分布最接近的是 GSM8K-High，JSD 只有 0.7157。这能帮助区分“文本表面更像”与“block 梯度更像”是否一致。
- representative high 样本预览：Adam owns a wood carving shop, if a block of basswood can create 3 figurines and a block of butternut wood can create 4 figurines, and a block of Aspen wood can make twice the amount of figurines c...
- representative low 样本预览：Teagan saved 200 pennies in her piggy bank. Rex has a mason jar filled with 100 nickels. Toni has 330 dimes stashed inside a giant mug. How much money did the three kids save altogether?Teagan save...
- GSM8K-High 相对 WikiText2 更突出的词包括：gallons, sours, hats, tank, mile, monday。

## 8. WebFine-Edu 梯度相似度分析
![WebFine-Edu weighted cosine 直方图](figures/webfine_edu_weighted_cosine_histogram.png)

![WebFine-Edu bucket x block cosine 热力图](figures/webfine_edu_bucket_block_cosine_heatmap.png)

![WebFine-Edu block x 7-linear 强度示例](figures/webfine_edu_block_linear_strength_examples.png)

| Subset | Combined Mean | Delta vs WikiText2 | Mean Abs Gap vs WikiText2 |
| --- | --- | --- | --- |
| WebFine-Edu-High | 0.6526 | -0.0008 | 0.0186 |
| WebFine-Edu-Mid | 0.6396 | -0.0137 | 0.0271 |
| WebFine-Edu-Low | 0.6409 | -0.0124 | 0.0198 |

- webfine_edu 候选池一共打分 4096 条样本。按 blockwise weighted cosine 分桶后，high / mid / low 的均值分别是 0.9816 / 0.9719 / 0.9428。
- 从量化结果看，和 WikiText2 最接近的是 WebFine-Edu-High，它的 Mean Abs Gap vs WikiText2 为 0.0186。如果这个桶同时就是 high，说明 blockwise 梯度相似度对该源域具备直接筛选价值。
- 单看综合均值，这个源域里最好的量化子集是 WebFine-Edu-High，Combined Mean 为 0.6526。这和“最像 WikiText2”不一定是同一个目标，报告里两者都保留。
- 文本统计上，和 WikiText2 词分布最接近的是 WebFine-Edu-High，JSD 只有 0.3972。这能帮助区分“文本表面更像”与“block 梯度更像”是否一致。
- representative high 样本预览：Updated on Dec.28, 2011. The Imperial Museum in Petrópolis is one of the most attractive cultural points of interest near Rio de Janeiro. Located in the town's historic center, the museum was once ...
- representative low 样本预览：Pod 1: Up to the Mark In this Nuffield Foundation activity students carry out an investigation into some sporting techniques to establish whether practice improves performance. They conduct researc...
- WebFine-Edu-High 相对 WikiText2 更突出的词包括：jews, loliondo, interfaith, tanzania, zionist, zephirah。

## 9. 结论
| Source | Highest Weighted Cosine Bucket | Closest to WikiText2 | Best Combined Mean | 按“接近 WikiText2”判定 | 按“综合均值最优”判定 |
| --- | --- | --- | --- | --- | --- |
| GSM8K | GSM8K-High (0.9664) | GSM8K-High (gap 0.0220) | GSM8K-Low (0.6419) | 成立 | 不成立 |
| WebFine-Edu | WebFine-Edu-High (0.9816) | WebFine-Edu-High (gap 0.0186) | WebFine-Edu-High (0.6526) | 成立 | 成立 |
| Overall | 各源域 high 桶 | 2/2 源域由 high 桶最接近 WikiText2 | 1/2 源域由 high 桶给出综合最优 | 成立 | 部分成立 |

- 这张表把“per-block 梯度相似度是否成立”拆成两个口径：主口径看 high 桶是否最接近 WikiText2 量化表现；更强口径看 high 桶是否同时就是该源域的综合最优量化子集。
- 对 GSM8K 来说，最接近 WikiText2 量化表现的是 GSM8K-High，它的 Mean Abs Gap vs WikiText2 为 0.0220。这直接回答了 per-block 梯度相似度在 GSM8K 内部是否能作为筛样标准。
- 对 WebFine-Edu 来说，最接近 WikiText2 量化表现的是 WebFine-Edu-High，它的 Mean Abs Gap vs WikiText2 为 0.0186。如果 high 不是最接近的一桶，就说明这个源域里“文本更像”与“block 梯度更像”并没有完全等价。
- 两个源域都保留了相同的排序规则和相同的 block 向量定义，因此结论可以直接横向比较；high / mid / low 的差别不再来自规则切换，而只来自候选池本身。
- 报告里的 block x 7-linear 热力图专门用于解释为什么某些样本虽然文本上接近，但 block 梯度分布仍和 WikiText2 偏离，或者反过来。
