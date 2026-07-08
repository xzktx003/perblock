# Qwen3-8B WikiText2 Anchor vs GSM8K Channel-Gradient Report

## 1. Experiment Setup
- model: /data01/home/chenzx/model/Qwen3-8B
- reference dataset: /data01/home/chenzx/project/auto-round/research/research-20260406/data/processed_calib/wikitext2_128x512.jsonl
- target dataset: /data01/home/chenzx/project/auto-round/calib_dataset_128samples_512seqlen/gsm8k_train_calib.jsonl
- channel metric: mean_square
- max length: 512
- processed reference samples: 2
- processed target samples: 3

## 2. Metric Definition
- layer-channel response: mean over batch/token of decoder-layer output-gradient strength; default uses mean square so each layer keeps hidden-size dimensionality.
- reference anchor: per-layer average channel response over the full WikiText2 calibration set.
- layer correlation: Spearman between the WikiText2 anchor channel scores and a GSM8K sample's channel scores.
- network score: anchor-layer-mass-weighted mean of layerwise Spearman values.

## 3. Anchor Summary
- layers: 36
- hidden size: 4096
- token stats: mean=512.00, min=512, max=512
- loss stats: mean=3.1309, std=0.1342
- strongest layer mass ratio: layer 0 -> 0.2213
- weakest layer mass ratio: layer 34 -> 0.0000

![WikiText2 anchor layer mass](figures/wikitext2_anchor_layer_mass.png)

![Top channel indices](figures/wikitext2_top_channel_indices.png)

完整的每层通道 index 排序已保存在 results 目录下的锚点排序 JSON 中，可直接用于后续筛样或改指标复算。

## 4. GSM8K Correlation Summary
- weighted Spearman: mean=0.3052, median=0.2984, max=0.3486, min=0.2686
- mean layer Spearman: mean=0.3272, std=0.0244
- weighted log-Pearson: mean=0.4430
- weighted log-cosine: mean=0.7986

![Weighted Spearman histogram](figures/gsm8k_weighted_spearman_hist.png)

![Layerwise Spearman](figures/gsm8k_layerwise_spearman.png)

## 5. Example GSM8K Cases

### Top Cases
- rank=1 sample_index=2 weighted_spearman=0.3486
  text: Alexis is applying for a new job and bought a new set of business clothes to wear to the interview. She went to a department store with a budget of $200 and ...
  top_layers=[16, 17, 15] bottom_layers=[23, 24, 25] mean_spearman=0.3614 loss=1.3720
- rank=2 sample_index=0 weighted_spearman=0.2984
  text: Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?Na...
  top_layers=[16, 17, 15] bottom_layers=[26, 23, 25] mean_spearman=0.3141 loss=1.1491

### Middle Cases
- rank=1 sample_index=2 weighted_spearman=0.3486
  text: Alexis is applying for a new job and bought a new set of business clothes to wear to the interview. She went to a department store with a budget of $200 and ...
  top_layers=[16, 17, 15] bottom_layers=[23, 24, 25] mean_spearman=0.3614 loss=1.3720
- rank=2 sample_index=0 weighted_spearman=0.2984
  text: Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?Na...
  top_layers=[16, 17, 15] bottom_layers=[26, 23, 25] mean_spearman=0.3141 loss=1.1491

### Bottom Cases
- rank=3 sample_index=1 weighted_spearman=0.2686
  text: James writes a 3-page letter to 2 different friends twice a week. How many pages does he write a year?He writes each friend 3*2=<<3*2=6>>6 pages a week So he...
  top_layers=[16, 15, 17] bottom_layers=[26, 25, 23] mean_spearman=0.3062 loss=1.0372
- rank=2 sample_index=0 weighted_spearman=0.2984
  text: Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?Na...
  top_layers=[16, 17, 15] bottom_layers=[26, 23, 25] mean_spearman=0.3141 loss=1.1491

## 6. Output Inventory
- anchor summary: results/wikitext2_anchor_summary.json
- anchor full rankings: results/wikitext2_anchor_rankings.json
- target scored samples: results/gsm8k_sample_scores.jsonl
- target ranked samples: results/gsm8k_ranked_samples.json
- numeric payloads: results/wikitext2_anchor_payload.npz and results/gsm8k_response_payload.npz
