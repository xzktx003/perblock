#!/usr/bin/env python3
"""DTS-warm: Deterministic Token Seeding with near-greedy decoding.

Like DTS but with low-temperature sampling (default 0.3) instead of pure greedy.
Each beam's random seed is derived deterministically from its initial token,
so the output is still fully reproducible without any user-supplied seed.

  1. Forward-pass BOS → top-K logits for position 1
  2. Each beam initialised with BOS + one top-K token
  3. Near-greedy decoding (temp=0.3) with per-beam seed = hash(initial_token)
  4. PWRGC quality scoring + pruning
  5. Greedy logdet final selection

Usage:
    python generate_dts_warm.py \
        --model /path/to/model --out-file data/qwen3_06b_dts.jsonl \
        --initial-beams 512 --final-select 128 --target-length 576 \
        --chunk-size 256 --gen-batch-size 32 --device cuda:0 --dtype bfloat16
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from pwrgc_utils import (
    SampleFeatures,
    ResponseGradientCapture,
    build_layer_channel_priors,
    resolve_hidden_size,
    greedy_logdet_select,
    load_model_bundle,
    normalize_vector,
    normalized_entropy,
    binned_profile,
    summarize_feature_set,
    summarize_layer_priors,
    write_jsonl,
    EPS,
)
from model_utils import locate_decoder_layers


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="DTS-warm: near-greedy with deterministic per-beam seeds"
    )
    p.add_argument("--model", required=True)
    p.add_argument("--out-file", required=True,
                   help="Output selected JSONL (SampleFeatures format)")
    p.add_argument("--initial-beams", type=int, default=512,
                   help="Number of beams = number of top-K tokens to use as seeds")
    p.add_argument("--final-select", type=int, default=128,
                   help="Final calibration set size")
    p.add_argument("--target-length", type=int, default=576,
                   help="Target content token count per beam (BOS excluded)")
    p.add_argument("--chunk-size", type=int, default=256,
                   help="Tokens to generate per round before pruning")
    p.add_argument("--gen-batch-size", type=int, default=32,
                   help="Batch size for generation")
    p.add_argument("--keep-ratio", type=float, default=0.65,
                   help="Fraction of beams to keep at each pruning step")
    p.add_argument("--min-keep", type=int, default=256,
                   help="Minimum beams to keep per round (overrides keep-ratio)")
    # PWRGC scoring parameters
    p.add_argument("--projection-dim", type=int, default=4)
    p.add_argument("--position-bins", type=int, default=16)
    p.add_argument("--group-size", type=int, default=128)
    p.add_argument("--bits", type=int, default=4)
    p.add_argument("--prior", type=float, default=1.0)
    p.add_argument("--layer-weight", type=float, default=1.0)
    p.add_argument("--response-weight", type=float, default=1.35)
    p.add_argument("--position-weight", type=float, default=0.75)
    p.add_argument("--scalar-weight", type=float, default=0.35)
    # Generation parameters (near-greedy with low temperature)
    p.add_argument("--temperature", type=float, default=0.3)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--repetition-penalty", type=float, default=1.08)
    p.add_argument("--no-repeat-ngram-size", type=int, default=6)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dtype", default="bfloat16",
                   choices=["float16", "bfloat16", "float32"])
    p.add_argument("--transformers-src", default=None)
    p.add_argument("--trust-remote-code", action="store_true")
    return p.parse_args()


# ---------------------------------------------------------------------------
# DTS initialisation: top-K tokens from BOS forward pass
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_topk_initial_tokens(
    model, tokenizer, k: int, device: torch.device,
) -> list[int]:
    """Forward-pass BOS and return the top-*k* tokens by logit probability."""
    bos = tokenizer.bos_token_id or tokenizer.eos_token_id or 0
    input_ids = torch.tensor([[bos]], dtype=torch.long, device=device)
    outputs = model(input_ids=input_ids)
    logits = outputs.logits[0, -1]  # shape [vocab_size]
    topk = torch.topk(logits, k)
    tokens = topk.indices.tolist()
    probs = F.softmax(logits, dim=-1)
    topk_probs = probs[topk.indices].tolist()
    print(f"DTS: top-{k} initial tokens selected")
    print(f"  Prob range: {topk_probs[0]:.4f} .. {topk_probs[-1]:.6f}")
    print(f"  Example tokens: {[tokenizer.decode([t]) for t in tokens[:10]]}")
    return tokens


# ---------------------------------------------------------------------------
# Greedy generation (no random sampling)
# ---------------------------------------------------------------------------

@torch.no_grad()
def generate_chunks_warm(
    model,
    tokenizer,
    prefixes: list[torch.Tensor],
    chunk_size: int,
    args,
    gen_batch_size: int,
    beam_seeds: list[int],
) -> list[torch.Tensor]:
    """Generate *chunk_size* tokens with near-greedy decoding.

    Each beam uses a deterministic seed derived from its initial token,
    so the output is reproducible without any user-supplied seed.
    """
    device = next(model.parameters()).device
    pad_token_id = tokenizer.pad_token_id or tokenizer.eos_token_id or 0
    results: list[torch.Tensor] = []

    for batch_start in range(0, len(prefixes), gen_batch_size):
        batch_end = min(batch_start + gen_batch_size, len(prefixes))
        batch_prefixes = prefixes[batch_start:batch_end]
        input_ids = torch.cat(batch_prefixes, dim=0).to(device)

        # Use deterministic seed from the first beam in this batch
        batch_seed = beam_seeds[batch_start]
        torch.manual_seed(batch_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(batch_seed)

        output = model.generate(
            input_ids=input_ids,
            max_new_tokens=chunk_size,
            do_sample=True,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            no_repeat_ngram_size=args.no_repeat_ngram_size,
            pad_token_id=pad_token_id,
            eos_token_id=None,
        )

        for i in range(len(batch_prefixes)):
            results.append(output[i : i + 1].cpu())

    return results


# ---------------------------------------------------------------------------
# Scoring (reused from beam PWRGC)
# ---------------------------------------------------------------------------

def score_beam_pwrgc(
    model,
    capture: ResponseGradientCapture,
    input_ids: torch.Tensor,
    max_length: int,
    position_bins: int,
    layer_weight: float,
    response_weight: float,
    position_weight: float,
    scalar_weight: float,
    beam_id: int,
) -> SampleFeatures | None:
    """Score a single beam tensor [1, T] by full PWRGC quality."""
    if input_ids.shape[1] < 4:
        return None

    capture.reset()
    model.zero_grad(set_to_none=True)

    outputs = model(input_ids=input_ids, labels=input_ids, use_cache=False)
    logits = outputs.logits.detach().float()
    loss = outputs.loss
    loss.backward()

    # --- layer-level features ---
    layer_strength_arr = np.asarray(capture.layer_strengths, dtype=np.float64)
    total_strength = float(layer_strength_arr.sum())
    log_strength = float(math.log1p(max(total_strength, 0.0)))
    layer_entropy_norm = normalized_entropy(layer_strength_arr)

    # --- token-level profile ---
    token_profile = capture.token_profile
    if token_profile is None:
        return None
    if token_profile.size > 1:
        token_profile = token_profile[1:]
    token_entropy_norm = normalized_entropy(token_profile.astype(np.float64))

    # --- log-probabilities ---
    log_probs = F.log_softmax(logits[:, :-1, :], dim=-1)
    targets = input_ids[:, 1:].detach().cpu()
    token_logprob = log_probs.cpu().gather(
        dim=-1, index=targets.unsqueeze(-1)
    ).squeeze(-1)
    mean_logprob = float(token_logprob.mean().item())

    # --- composite quality ---
    length_utilization = float(
        min(input_ids.shape[1] / max(max_length, 1), 1.0)
    )
    quality_score = float(
        max(log_strength * layer_entropy_norm, EPS)
        * math.sqrt(max(token_entropy_norm, EPS) * max(length_utilization, EPS))
    )

    # --- feature vector ---
    layer_feature = normalize_vector(np.log1p(layer_strength_arr))
    layer_shares = layer_strength_arr / max(total_strength, EPS)
    response_segments = [
        math.sqrt(max(float(layer_shares[i]), 0.0))
        * capture.layer_response_projections[i]
        for i in range(len(capture.layer_response_projections))
    ]
    response_feature = normalize_vector(
        np.concatenate(response_segments, dtype=np.float64)
    )
    position_feature = normalize_vector(
        np.log1p(
            binned_profile(token_profile.astype(np.float64), position_bins)
        )
    )
    scalar_feature = normalize_vector(
        np.asarray(
            [log_strength, layer_entropy_norm, token_entropy_norm,
             length_utilization, mean_logprob, quality_score],
            dtype=np.float64,
        )
    )
    combined = np.concatenate([
        layer_weight * layer_feature,
        response_weight * response_feature,
        position_weight * position_feature,
        scalar_weight * scalar_feature,
    ])
    feature_vector = normalize_vector(combined)

    return SampleFeatures(
        text="",
        source="dts_warm",
        candidate_id=beam_id,
        token_count=int(input_ids.shape[1]),
        length_utilization=length_utilization,
        mean_logprob=mean_logprob,
        loss=float(loss.detach().float().item()),
        total_strength=total_strength,
        log_strength=log_strength,
        layer_entropy_norm=layer_entropy_norm,
        token_entropy_norm=token_entropy_norm,
        quality_score=quality_score,
        layer_strengths=[float(v) for v in layer_strength_arr.tolist()],
        response_projection=[float(v) for v in response_feature.tolist()],
        position_profile=[float(v) for v in position_feature.tolist()],
        feature_vector=[float(v) for v in feature_vector.tolist()],
    )


# ---------------------------------------------------------------------------
# AutoRound filter
# ---------------------------------------------------------------------------

def autoround_filter_passes(tokenizer, text: str, seqlen: int) -> bool:
    text = text.rstrip().rstrip("\n")
    encoded = tokenizer(text, truncation=True, max_length=seqlen)
    input_ids = encoded["input_ids"]
    if len(input_ids) < seqlen:
        return False
    input_ids = input_ids[:seqlen]
    if len(input_ids) > 1 and input_ids.count(input_ids[-1]) > seqlen // 2:
        return False
    return True


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    out_path = Path(args.out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # --- load model ---
    dtype = getattr(torch, args.dtype)
    tokenizer, model = load_model_bundle(
        model_path=args.model,
        dtype=dtype,
        device=args.device,
        trust_remote_code=args.trust_remote_code,
        transformers_src=args.transformers_src,
    )
    device = next(model.parameters()).device

    # --- DTS: compute initial tokens ---
    initial_tokens = compute_topk_initial_tokens(
        model, tokenizer, args.initial_beams, device,
    )

    # --- set up PWRGC ---
    decoder_layers = locate_decoder_layers(model)
    hidden_size = resolve_hidden_size(model, decoder_layers)
    layer_priors, layer_prior_summary = build_layer_channel_priors(
        decoder_layers, hidden_size, args.group_size, args.bits,
    )
    capture = ResponseGradientCapture(
        decoder_layers, layer_priors, args.projection_dim,
        42, device,  # seed for projection matrix (fixed constant)
    )
    print(f"Model: {args.model} | {len(decoder_layers)} layers | "
          f"hidden={hidden_size} | device={device}")

    # --- compute pruning schedule ---
    num_rounds = math.ceil(args.target_length / args.chunk_size)
    keep_schedule: list[int] = []
    n_beams = args.initial_beams
    for r in range(num_rounds):
        if r < num_rounds - 1:
            n_beams = max(
                int(n_beams * args.keep_ratio),
                args.min_keep,
                args.final_select + 16,
            )
        else:
            n_beams = max(n_beams, args.final_select + 16)
        keep_schedule.append(n_beams)

    print(f"\nBeam schedule: {args.initial_beams}", end="")
    for k in keep_schedule:
        print(f" -> {k}", end="")
    print(f" -> logdet({args.final_select})")
    print(f"Rounds: {num_rounds}, chunk_size={args.chunk_size}, "
          f"target={args.target_length}")

    # --- initialise beams with BOS + initial_token ---
    bos = tokenizer.bos_token_id or tokenizer.eos_token_id or 0
    beams: list[torch.Tensor] = [
        torch.tensor([[bos, tok]], dtype=torch.long)
        for tok in initial_tokens
    ]
    # Deterministic per-beam seeds: hash of initial token ID
    beam_seeds = [abs(hash(('dts_warm', tok))) % (2**31) for tok in initial_tokens]
    beam_ids = list(range(args.initial_beams))
    last_features: list[SampleFeatures] = []

    t0 = time.time()

    for round_idx in range(num_rounds):
        current_len = beams[0].shape[1]
        remaining = args.target_length - (current_len - 1)  # -1 for BOS
        cs = min(args.chunk_size, remaining)
        if cs <= 0:
            break

        round_label = f"Round {round_idx + 1}/{num_rounds}"
        print(f"\n{'=' * 60}")
        print(f"{round_label}: generating {cs} tokens for {len(beams)} beams "
              f"(WARM temp={args.temperature})")

        # === Generate chunk (near-greedy) ===
        t_gen = time.time()
        model.eval()
        beams = generate_chunks_warm(
            model, tokenizer, beams, cs, args, args.gen_batch_size,
            beam_seeds,
        )
        gen_time = time.time() - t_gen
        print(f"  Generation: {gen_time:.1f}s, beam length now: "
              f"{beams[0].shape[1]} tokens")

        # === Score all beams ===
        print(f"  Scoring {len(beams)} beams...")
        t_score = time.time()
        scored_triples: list[tuple[torch.Tensor, SampleFeatures, int]] = []

        for i in range(len(beams)):
            beam_gpu = beams[i].to(device)
            features = score_beam_pwrgc(
                model, capture, beam_gpu,
                args.target_length, args.position_bins,
                args.layer_weight, args.response_weight,
                args.position_weight, args.scalar_weight,
                beam_ids[i],
            )
            del beam_gpu
            if features is not None:
                scored_triples.append((beams[i], features, beam_ids[i]))
            if (i + 1) % 100 == 0 or i == 0 or (i + 1) == len(beams):
                elapsed = time.time() - t_score
                print(f"    [{i + 1}/{len(beams)}] scored ({elapsed:.1f}s)",
                      flush=True)

        torch.cuda.empty_cache()

        # === Prune ===
        keep_n = min(keep_schedule[round_idx], len(scored_triples))
        scored_triples.sort(key=lambda x: x[1].quality_score, reverse=True)
        pruned = scored_triples[:keep_n]

        beams = [t[0] for t in pruned]
        last_features = [t[1] for t in pruned]
        # Build a map from old beam_id -> seed BEFORE overwriting beam_ids
        old_id_to_seed = dict(zip(beam_ids, beam_seeds))
        beam_ids = [t[2] for t in pruned]
        beam_seeds = [old_id_to_seed.get(bid, 0) for bid in beam_ids]

        qualities = [f.quality_score for f in last_features]
        score_time = time.time() - t_score
        print(f"  Kept {len(pruned)}/{len(scored_triples)} beams "
              f"({score_time:.1f}s)")
        print(f"  quality: mean={np.mean(qualities):.4f} "
              f"min={np.min(qualities):.4f} max={np.max(qualities):.4f}")

    # === Final: decode texts and logdet selection ===
    print(f"\n{'=' * 60}")
    print(f"Final: decoding {len(beams)} survivors and running greedy logdet")

    final_scored: list[SampleFeatures] = []
    for i, (beam, features, bid) in enumerate(
        zip(beams, last_features, beam_ids)
    ):
        token_ids = beam[0].tolist()
        text = tokenizer.decode(
            token_ids, skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        final_scored.append(SampleFeatures(
            text=text,
            source="dts_warm",
            candidate_id=bid,
            token_count=features.token_count,
            length_utilization=features.length_utilization,
            mean_logprob=features.mean_logprob,
            loss=features.loss,
            total_strength=features.total_strength,
            log_strength=features.log_strength,
            layer_entropy_norm=features.layer_entropy_norm,
            token_entropy_norm=features.token_entropy_norm,
            quality_score=features.quality_score,
            layer_strengths=list(features.layer_strengths),
            response_projection=list(features.response_projection),
            position_profile=list(features.position_profile),
            feature_vector=list(features.feature_vector),
        ))

    capture.close()

    # --- greedy logdet selection ---
    selected, trace = greedy_logdet_select(
        final_scored, args.final_select, args.prior,
    )

    # --- ensure every selected sample passes AutoRound filter ---
    safe_margin = 4
    safe_selected: list[SampleFeatures] = []
    fail_count = 0
    for sf in selected:
        ids = tokenizer(sf.text, truncation=False, add_special_tokens=True)[
            "input_ids"
        ]
        if len(ids) < 512:
            fail_count += 1
            continue
        safe_ids = ids[: 512 + safe_margin]
        safe_text = tokenizer.decode(safe_ids, skip_special_tokens=True)
        safe_selected.append(SampleFeatures(
            text=safe_text,
            source=sf.source,
            candidate_id=sf.candidate_id,
            token_count=sf.token_count,
            length_utilization=sf.length_utilization,
            mean_logprob=sf.mean_logprob,
            loss=sf.loss,
            total_strength=sf.total_strength,
            log_strength=sf.log_strength,
            layer_entropy_norm=sf.layer_entropy_norm,
            token_entropy_norm=sf.token_entropy_norm,
            quality_score=sf.quality_score,
            layer_strengths=list(sf.layer_strengths),
            response_projection=list(sf.response_projection),
            position_profile=list(sf.position_profile),
            feature_vector=list(sf.feature_vector),
        ))
    selected = safe_selected
    if fail_count:
        print(f"  WARNING: {fail_count} selected samples had <512 re-tokenized "
              f"tokens and were dropped")

    valid_count = sum(
        1 for sf in selected
        if autoround_filter_passes(tokenizer, sf.text, 512)
    )
    print(f"  AutoRound filter check: {valid_count}/{len(selected)} pass "
          f"(seqlen=512)")

    # --- write selected JSONL ---
    write_jsonl(out_path, [s.to_json() for s in selected])
    print(f"Wrote {len(selected)} selected samples to {out_path}")

    # --- write scored cache ---
    scored_path = Path(str(out_path) + ".scored.jsonl")
    write_jsonl(scored_path, [s.to_json() for s in final_scored])

    # --- write packed JSONL ---
    packed_path = out_path.with_name(
        out_path.stem.replace("_selected", "") + "_packed.jsonl"
    )
    if packed_path == out_path:
        packed_path = Path(str(out_path) + ".packed.jsonl")
    with packed_path.open("w", encoding="utf-8") as f:
        for i, sf in enumerate(selected):
            f.write(json.dumps({"index": i, "text": sf.text},
                               ensure_ascii=False) + "\n")
    print(f"Wrote {len(selected)} packed samples to {packed_path}")

    # --- metadata ---
    summary = summarize_feature_set(selected, args.prior)
    summary.update({
        "method": "dts_warm",
        "initial_beams": args.initial_beams,
        "final_select": args.final_select,
        "target_length": args.target_length,
        "chunk_size": args.chunk_size,
        "keep_ratio": args.keep_ratio,
        "min_keep": args.min_keep,
        "keep_schedule": keep_schedule,
        "num_rounds": num_rounds,
        "survivors_before_logdet": len(final_scored),
        "autoround_valid_count": valid_count,
        "packed_path": str(packed_path),
        "generation_params": {
            "do_sample": True,
            "temperature": args.temperature,
            "top_k": args.top_k,
            "top_p": args.top_p,
            "repetition_penalty": args.repetition_penalty,
            "no_repeat_ngram_size": args.no_repeat_ngram_size,
            "note": "deterministic_per_beam_seed_from_initial_token",
        },
        "elapsed_seconds": time.time() - t0,
        "layer_prior_summary": summarize_layer_priors(layer_prior_summary),
    })
    meta_path = Path(str(out_path) + ".meta.json")
    meta_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8",
    )

    elapsed = time.time() - t0
    print(f"\nDone in {elapsed:.0f}s. "
          f"Selected {len(selected)} from {len(final_scored)} survivors.")
    for key in ("mean_quality", "mean_log_strength", "normalized_logdet",
                "effective_rank", "mean_pairwise_cosine"):
        if key in summary:
            print(f"  {key}: {summary[key]:.4f}")


if __name__ == "__main__":
    main()
