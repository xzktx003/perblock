#!/usr/bin/env python3
"""Combine scored JSONL files from multiple beam_v3 seed runs and reselect via logdet.

Usage:
  python combine_scored.py \
    --scored-files seed1.scored.jsonl seed2.scored.jsonl ... \
    --out-dir output/ \
    --tokenizer /path/to/model \
    --n-select 128
"""
import argparse, json, os, sys, math
import numpy as np
from dataclasses import asdict, fields

sys.path.insert(0, os.path.dirname(__file__))
from pwrgc_utils import SampleFeatures, greedy_logdet_select


def load_scored(fpath):
    """Load scored JSONL, tolerant of extra/missing fields."""
    valid_keys = {f.name for f in fields(SampleFeatures)}
    samples = []
    with open(fpath) as f:
        for line in f:
            d = json.loads(line)
            filtered = {k: v for k, v in d.items() if k in valid_keys}
            samples.append(SampleFeatures(**filtered))
    return samples


def pack_concat(texts, tokenizer, seqlen=512, nsamples=128):
    """Concat all texts into one token stream, then split into fixed-length windows.

    Matches the concat logic used by preprocess_calib_datasets.py.
    """
    import random as _random
    _random.seed(42)
    _random.shuffle(texts)

    # Tokenize all and concatenate
    all_ids = []
    for t in texts:
        ids = tokenizer(t.strip(), add_special_tokens=False).input_ids
        all_ids.extend(ids)

    # Split into seqlen+margin chunks
    margin = 10
    chunk_size = seqlen + margin
    results = []
    for start in range(0, len(all_ids) - chunk_size + 1, chunk_size):
        chunk_ids = all_ids[start:start + chunk_size]
        text = tokenizer.decode(chunk_ids, skip_special_tokens=False,
                                clean_up_tokenization_spaces=False)
        retok = tokenizer(text, add_special_tokens=False).input_ids
        if len(retok) >= seqlen:
            results.append(text)
        if len(results) >= nsamples:
            break
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scored-files", nargs="+", required=True)
    p.add_argument("--n-select", type=int, default=128)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--tokenizer", required=True,
                   help="Tokenizer path (model dir)")
    args = p.parse_args()

    # Load all candidates
    all_samples = []
    source_counts = {}
    for fpath in args.scored_files:
        samples = load_scored(fpath)
        fname = os.path.basename(fpath)
        source_counts[fname] = len(samples)
        # Reassign candidate_id to avoid collisions
        offset = len(all_samples)
        for i, s in enumerate(samples):
            s.candidate_id = offset + i
        all_samples.extend(samples)
        print(f"  Loaded {len(samples)} from {fname}")

    print(f"Total candidates: {len(all_samples)}")

    # Filter: must have text
    all_samples = [s for s in all_samples if s.text and len(s.text.strip()) > 10]
    print(f"After text filter: {len(all_samples)}")

    # Logdet selection (prior=1.0 matches beam_v3 default)
    selected, _details = greedy_logdet_select(all_samples, args.n_select, prior=1.0)
    print(f"Selected {len(selected)} by logdet")

    # Track source distribution of selected
    sel_sources = {}
    for sf in selected:
        src = sf.source if sf.source else "unknown"
        sel_sources[src] = sel_sources.get(src, 0) + 1
    print(f"Source distribution in selected: {sel_sources}")

    # Save
    os.makedirs(args.out_dir, exist_ok=True)
    sel_path = os.path.join(args.out_dir, "selected.jsonl")
    with open(sel_path, "w") as f:
        for sf in selected:
            f.write(json.dumps(asdict(sf), ensure_ascii=False) + "\n")

    # Concat packing
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    texts = [sf.text for sf in selected]
    packed = pack_concat(texts, tokenizer, seqlen=512, nsamples=128)

    concat_path = os.path.join(args.out_dir, "concat_packed.jsonl")
    with open(concat_path, "w") as f:
        for text in packed:
            json.dump({"text": text}, f, ensure_ascii=False)
            f.write("\n")
    print(f"Concat packed: {len(packed)} entries -> {concat_path}")

    # Diversity metrics
    fvecs = np.array([sf.feature_vector for sf in selected])
    gram = fvecs @ fvecs.T
    gram += 1e-6 * np.eye(len(gram))
    _, logdet = np.linalg.slogdet(gram)
    n = len(selected)
    norm_logdet = logdet / n if n > 0 else 0.0

    # Effective rank
    U, S, _ = np.linalg.svd(fvecs, full_matrices=False)
    S_pos = S[S > 1e-10]
    p_sv = S_pos / S_pos.sum()
    eff_rank = float(np.exp(-np.sum(p_sv * np.log(p_sv))))

    mean_q = float(np.mean([sf.quality_score for sf in selected]))
    cos_sim = gram / (np.sqrt(np.diag(gram))[:, None] * np.sqrt(np.diag(gram))[None, :] + 1e-10)
    np.fill_diagonal(cos_sim, 0)
    mean_cos = float(cos_sim.sum() / (n * (n - 1)))

    print(f"Metrics: logdet={norm_logdet:.4f} eff_rank={eff_rank:.2f} "
          f"mean_quality={mean_q:.4f} mean_cos={mean_cos:.4f}")

    meta = {
        "method": "multiseed_ensemble",
        "n_select": len(selected),
        "n_candidates": len(all_samples),
        "source_files": [os.path.basename(f) for f in args.scored_files],
        "source_counts": source_counts,
        "selected_source_dist": sel_sources,
        "normalized_logdet": norm_logdet,
        "effective_rank": eff_rank,
        "mean_quality": mean_q,
        "mean_pairwise_cosine": mean_cos,
        "concat_entries": len(packed),
    }
    with open(os.path.join(args.out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print("Done.")


if __name__ == "__main__":
    main()
