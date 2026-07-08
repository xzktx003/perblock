#!/usr/bin/env python3
"""GEAS: Gradient-Entropy Adaptive Sampling for Quantization Calibration.

A stable, seed-independent method that combines gradient response intensity with
logit-derived loss statistics to produce robust calibration sets across model sizes.

Key innovations over beam_pwrgc:
1. Model-intrinsic seed: derived from weight statistics, eliminating user seed
   sensitivity; the same model always produces the same calibration set.
2. Self-calibrating Gaussian loss weighting: normalizes quality metric by the
   model's own typical loss distribution, enabling consistent behavior across
   different model sizes.
3. Multi-temperature beam groups: different beam groups use different temperatures
   for systematic diversity without random seed dependency.
4. Integrated concat output: produces both individual texts and concatenated
   windows ready for direct AutoRound consumption.

Quality metric:
    Q_GEAS(x) = gradient_intensity * logit_coherence * structural_diversity

  where:
    gradient_intensity = log(1 + S) * H_layer
        S = total gradient strength (sum of per-layer squared weighted gradients)
        H_layer = normalized entropy of layer-wise gradient distribution
    logit_coherence = exp(-0.5 * ((loss - mu_loss) / sigma_loss)^2)
        mu_loss = median loss from current round (robust, self-calibrating)
        sigma_loss = 1.4826 * MAD(losses) (robust scale estimate)
    structural_diversity = sqrt(H_token)
        H_token = normalized entropy of token-level gradient profile

Usage:
    python generate_geas.py \\
        --model /path/to/model --out-dir data/qwen3_06b_geas \\
        --device cuda:0 --dtype bfloat16
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from pwrgc_utils import (
    EPS,
    ResponseGradientCapture,
    SampleFeatures,
    binned_profile,
    build_layer_channel_priors,
    greedy_logdet_select,
    load_model_bundle,
    normalize_vector,
    normalized_entropy,
    resolve_hidden_size,
    summarize_feature_set,
    summarize_layer_priors,
    write_jsonl,
)
from model_utils import locate_decoder_layers


# ---------------------------------------------------------------------------
# Beam state
# ---------------------------------------------------------------------------

@dataclass
class BeamState:
    """Tracks one beam's tensor, metadata and optional PWRGC features."""
    tensor: torch.Tensor          # [1, T] token ids on CPU
    beam_id: int
    temperature: float
    features: SampleFeatures | None = None
    geas_quality: float = 0.0


# ---------------------------------------------------------------------------
# Arguments
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="GEAS calibration generation")
    p.add_argument("--model", required=True)
    p.add_argument("--out-dir", required=True,
                   help="Output directory for all artifacts")
    # Beam schedule
    p.add_argument("--initial-beams", type=int, default=0,
                   help="Total beams. 0 = auto-scale by model size.")
    p.add_argument("--final-select", type=int, default=128)
    p.add_argument("--target-length", type=int, default=576,
                   help="Target content tokens per beam (>512 for safety)")
    p.add_argument("--chunk-size", type=int, default=128)
    p.add_argument("--keep-ratio", type=float, default=0.60)
    p.add_argument("--min-keep", type=int, default=0,
                   help="0 = auto-scale (2.5 * final-select)")
    p.add_argument("--nwindows", type=int, default=128,
                   help="Number of concat windows to output")
    p.add_argument("--seqlen", type=int, default=512,
                   help="Window size for concat output")
    # PWRGC scoring (kept compatible)
    p.add_argument("--projection-dim", type=int, default=4)
    p.add_argument("--position-bins", type=int, default=16)
    p.add_argument("--group-size", type=int, default=128)
    p.add_argument("--bits", type=int, default=4)
    p.add_argument("--prior", type=float, default=1.0)
    p.add_argument("--layer-weight", type=float, default=1.0)
    p.add_argument("--response-weight", type=float, default=1.35)
    p.add_argument("--position-weight", type=float, default=0.75)
    p.add_argument("--scalar-weight", type=float, default=0.35)
    # Loss filter
    p.add_argument("--loss-filter-z", type=float, default=2.5,
                   help="Loss outlier filter threshold (z-score). "
                        "Samples within this range keep full quality.")
    # Multi-temperature
    p.add_argument("--temperatures", type=float, nargs="+",
                   default=[0.85, 0.95, 1.05, 1.15],
                   help="Temperature per beam group (diversity control)")
    # Generation
    p.add_argument("--gen-batch-size", type=int, default=32)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--repetition-penalty", type=float, default=1.08)
    p.add_argument("--no-repeat-ngram-size", type=int, default=6)
    # Seed (0 = model-intrinsic)
    p.add_argument("--seed", type=int, default=0,
                   help="0 = derive from model weights (recommended)")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dtype", default="bfloat16",
                   choices=["float16", "bfloat16", "float32"])
    p.add_argument("--transformers-src", default=None)
    p.add_argument("--trust-remote-code", action="store_true")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Model-intrinsic seed
# ---------------------------------------------------------------------------

def compute_model_intrinsic_seed(model: torch.nn.Module) -> int:
    """Derive a deterministic seed from model weight statistics.

    The seed depends only on the model's parameters, not on any user input.
    Same model → same seed → same calibration set, every time.
    """
    h = hashlib.sha256()
    for name, param in model.named_parameters():
        # Use mean and std of each parameter tensor — fast and stable
        data = param.data.float()
        mean_val = data.mean().item()
        std_val = data.std().item()
        h.update(name.encode("utf-8"))
        h.update(struct.pack("dd", mean_val, std_val))
    digest = int.from_bytes(h.digest()[:4], "big")
    return digest % (2**31)


# ---------------------------------------------------------------------------
# Generation with per-group temperatures
# ---------------------------------------------------------------------------

@torch.no_grad()
def generate_chunks_multitemp(
    model,
    tokenizer,
    beams: list[BeamState],
    chunk_size: int,
    gen_batch_size: int,
    base_seed: int,
    args,
) -> list[BeamState]:
    """Generate *chunk_size* new tokens for each beam, grouped by temperature."""
    device = next(model.parameters()).device
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id or 0

    # Group beams by temperature for efficient batching
    temp_groups: dict[float, list[int]] = defaultdict(list)
    for i, beam in enumerate(beams):
        temp_groups[beam.temperature].append(i)

    new_tensors: list[torch.Tensor | None] = [None] * len(beams)

    for temp, indices in temp_groups.items():
        for batch_start in range(0, len(indices), gen_batch_size):
            batch_end = min(batch_start + gen_batch_size, len(indices))
            batch_indices = indices[batch_start:batch_end]
            input_ids = torch.cat(
                [beams[i].tensor for i in batch_indices], dim=0
            ).to(device)

            # Deterministic seed per batch position
            torch.manual_seed(base_seed + batch_start + int(temp * 10000))
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(base_seed + batch_start + int(temp * 10000))

            output = model.generate(
                input_ids=input_ids,
                max_new_tokens=chunk_size,
                do_sample=True,
                top_k=args.top_k,
                top_p=args.top_p,
                temperature=temp,
                repetition_penalty=args.repetition_penalty,
                no_repeat_ngram_size=args.no_repeat_ngram_size,
                pad_token_id=pad_id,
                eos_token_id=None,
            )
            for j, idx in enumerate(batch_indices):
                new_tensors[idx] = output[j:j+1].cpu()

    for i in range(len(beams)):
        if new_tensors[i] is not None:
            beams[i].tensor = new_tensors[i]
    return beams


# ---------------------------------------------------------------------------
# PWRGC scoring (one beam at a time)
# ---------------------------------------------------------------------------

def score_beam(
    model,
    capture: ResponseGradientCapture,
    beam: BeamState,
    max_length: int,
    position_bins: int,
    layer_weight: float,
    response_weight: float,
    position_weight: float,
    scalar_weight: float,
) -> BeamState:
    """Score a single beam by PWRGC features (forward + backward)."""
    device = next(model.parameters()).device
    input_ids = beam.tensor.to(device)
    if input_ids.shape[1] < 4:
        return beam

    capture.reset()
    model.zero_grad(set_to_none=True)

    outputs = model(input_ids=input_ids, labels=input_ids, use_cache=False)
    logits = outputs.logits.detach().float()
    loss = outputs.loss
    loss.backward()

    layer_strength_arr = np.asarray(capture.layer_strengths, dtype=np.float64)
    total_strength = float(layer_strength_arr.sum())
    log_strength = float(math.log1p(max(total_strength, 0.0)))
    layer_entropy_norm = normalized_entropy(layer_strength_arr)

    token_profile = capture.token_profile
    if token_profile is None:
        return beam
    if token_profile.size > 1:
        token_profile = token_profile[1:]
    token_entropy_norm = normalized_entropy(token_profile.astype(np.float64))

    log_probs = F.log_softmax(logits[:, :-1, :], dim=-1)
    targets = input_ids[:, 1:].detach().cpu()
    token_logprob = log_probs.cpu().gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
    mean_logprob = float(token_logprob.mean().item())

    length_utilization = float(min(input_ids.shape[1] / max(max_length, 1), 1.0))

    # Build feature vector (same as PWRGC for logdet compatibility)
    layer_feature = normalize_vector(np.log1p(layer_strength_arr))
    layer_shares = layer_strength_arr / max(total_strength, EPS)
    response_segments = [
        math.sqrt(max(float(layer_shares[i]), 0.0))
        * capture.layer_response_projections[i]
        for i in range(len(capture.layer_response_projections))
    ]
    response_feature = normalize_vector(np.concatenate(response_segments, dtype=np.float64))
    position_feature = normalize_vector(
        np.log1p(binned_profile(token_profile.astype(np.float64), position_bins))
    )
    scalar_feature = normalize_vector(
        np.asarray(
            [log_strength, layer_entropy_norm, token_entropy_norm,
             length_utilization, mean_logprob, 0.0],  # quality filled later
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

    beam.features = SampleFeatures(
        text="",
        source=f"geas_t{beam.temperature:.2f}",
        candidate_id=beam.beam_id,
        token_count=int(input_ids.shape[1]),
        length_utilization=length_utilization,
        mean_logprob=mean_logprob,
        loss=float(loss.detach().float().item()),
        total_strength=total_strength,
        log_strength=log_strength,
        layer_entropy_norm=layer_entropy_norm,
        token_entropy_norm=token_entropy_norm,
        quality_score=0.0,  # will be set by GEAS quality
        layer_strengths=[float(v) for v in layer_strength_arr.tolist()],
        response_projection=[float(v) for v in response_feature.tolist()],
        position_profile=[float(v) for v in position_feature.tolist()],
        feature_vector=[float(v) for v in feature_vector.tolist()],
    )
    del input_ids
    return beam


# ---------------------------------------------------------------------------
# GEAS quality metric (self-calibrating)
# ---------------------------------------------------------------------------

@dataclass
class LossStats:
    center: float = 0.0
    scale: float = 1.0
    n: int = 0


def compute_loss_stats(beams: list[BeamState]) -> LossStats:
    """Compute robust loss statistics from scored beams."""
    losses = [b.features.loss for b in beams if b.features is not None]
    if not losses:
        return LossStats()
    arr = np.array(losses, dtype=np.float64)
    center = float(np.median(arr))
    mad = float(np.median(np.abs(arr - center)))
    scale = max(1.4826 * mad, float(np.std(arr)) * 0.5, 0.01)
    return LossStats(center=center, scale=scale, n=len(losses))


def compute_geas_quality(features: SampleFeatures, loss_stats: LossStats,
                         loss_filter_z: float = 2.5) -> float:
    """GEAS quality = gradient_intensity × structural_diversity × mild_loss_gate.

    gradient_intensity:  log(1+S) * H_layer
        Measures how strongly the model's quantization-sensitive channels respond.

    structural_diversity:  sqrt(H_token)
        Prefers text where gradient response is spread across token positions.

    mild_loss_gate:  1.0 if |z| <= loss_filter_z, else exp(-0.5*(|z|-threshold)^2)
        Only penalizes extreme loss outliers. Normal-range samples are unaffected.
        Loss information is preserved in the feature vector for logdet diversity.
    """
    gradient_intensity = float(
        max(features.log_strength * features.layer_entropy_norm, EPS)
    )

    structural_diversity = float(math.sqrt(max(features.token_entropy_norm, EPS)))

    # Mild loss gate: flat top, gentle rolloff for extreme outliers
    loss_z = abs((features.loss - loss_stats.center) / max(loss_stats.scale, 0.01))
    if loss_z <= loss_filter_z:
        mild_loss_gate = 1.0
    else:
        excess = loss_z - loss_filter_z
        mild_loss_gate = float(math.exp(-0.5 * excess * excess))

    return gradient_intensity * structural_diversity * mild_loss_gate


def apply_geas_quality(beams: list[BeamState], loss_stats: LossStats,
                       loss_filter_z: float = 2.5) -> list[BeamState]:
    """Compute and assign GEAS quality scores to all scored beams."""
    for beam in beams:
        if beam.features is not None:
            q = compute_geas_quality(beam.features, loss_stats, loss_filter_z)
            beam.geas_quality = q
            beam.features.quality_score = q
    return beams


# ---------------------------------------------------------------------------
# Balanced pruning (maintain temperature group diversity)
# ---------------------------------------------------------------------------

def balanced_prune(beams: list[BeamState], keep_n: int) -> list[BeamState]:
    """Prune beams to keep_n, maintaining approximate temperature group balance."""
    scored = [b for b in beams if b.features is not None]
    if len(scored) <= keep_n:
        return scored

    # Group by temperature
    groups: dict[float, list[BeamState]] = defaultdict(list)
    for b in scored:
        groups[b.temperature].append(b)

    # Sort within groups by GEAS quality
    for temp in groups:
        groups[temp].sort(key=lambda b: b.geas_quality, reverse=True)

    # Allocate slots proportionally, then fill remainder by global quality
    n_groups = len(groups)
    base_per_group = keep_n // max(n_groups, 1)
    remainder = keep_n - base_per_group * n_groups

    selected: list[BeamState] = []
    overflow: list[BeamState] = []

    for temp in sorted(groups.keys()):
        group = groups[temp]
        n_take = base_per_group
        selected.extend(group[:n_take])
        overflow.extend(group[n_take:])

    # Fill remainder from overflow by global quality
    overflow.sort(key=lambda b: b.geas_quality, reverse=True)
    selected.extend(overflow[:remainder])

    return selected[:keep_n]


# ---------------------------------------------------------------------------
# AutoRound filter proxy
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
# Concat into windows
# ---------------------------------------------------------------------------

def concat_texts_to_windows(
    tokenizer,
    texts: list[str],
    nwindows: int,
    seqlen: int,
) -> list[str]:
    """Concatenate texts with EOS separators into fixed-length windows."""
    eos_id = tokenizer.eos_token_id
    all_ids: list[int] = []
    for text in texts:
        ids = tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
        all_ids.extend(ids)
        if eos_id is not None:
            all_ids.append(eos_id)

    windows: list[str] = []
    for start in range(0, len(all_ids), seqlen):
        if len(windows) >= nwindows:
            break
        chunk = all_ids[start : start + seqlen]
        if len(chunk) < seqlen:
            break
        text = tokenizer.decode(chunk, skip_special_tokens=False,
                                clean_up_tokenization_spaces=False)
        windows.append(text)
    return windows


# ---------------------------------------------------------------------------
# Auto-scale parameters by model size
# ---------------------------------------------------------------------------

def auto_scale_params(args, model: torch.nn.Module) -> argparse.Namespace:
    """Adapt beam parameters based on model size."""
    total_params = sum(p.numel() for p in model.parameters()) / 1e9  # billions
    print(f"Model size: ~{total_params:.1f}B parameters")

    if args.initial_beams == 0:
        if total_params < 1.0:
            args.initial_beams = 512
        elif total_params < 5.0:
            args.initial_beams = 640
        else:
            args.initial_beams = 768
        print(f"  Auto initial-beams: {args.initial_beams}")

    if args.min_keep == 0:
        args.min_keep = max(int(2.5 * args.final_select), args.final_select + 32)
        print(f"  Auto min-keep: {args.min_keep}")

    # Adjust gen batch size for memory
    if total_params > 6.0 and args.gen_batch_size > 16:
        args.gen_batch_size = 16
        print(f"  Auto gen-batch-size: {args.gen_batch_size}")
    elif total_params > 3.0 and args.gen_batch_size > 24:
        args.gen_batch_size = 24
        print(f"  Auto gen-batch-size: {args.gen_batch_size}")

    return args


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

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

    # --- model-intrinsic seed ---
    if args.seed == 0:
        args.seed = compute_model_intrinsic_seed(model)
        print(f"Model-intrinsic seed: {args.seed}")
    else:
        print(f"User-specified seed: {args.seed}")
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # --- auto-scale beam parameters ---
    args = auto_scale_params(args, model)

    # --- set up PWRGC capture ---
    decoder_layers = locate_decoder_layers(model)
    hidden_size = resolve_hidden_size(model, decoder_layers)
    layer_priors, layer_prior_summary = build_layer_channel_priors(
        decoder_layers, hidden_size, args.group_size, args.bits,
    )
    capture = ResponseGradientCapture(
        decoder_layers, layer_priors, args.projection_dim,
        args.seed, device,
    )
    print(f"Model: {args.model}")
    print(f"  {len(decoder_layers)} layers, hidden={hidden_size}, device={device}")
    print(f"  Temperatures: {args.temperatures}")

    # --- compute beam schedule ---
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
        print(f" → {k}", end="")
    print(f" → logdet({args.final_select})")
    print(f"Rounds: {num_rounds}, chunk={args.chunk_size}, "
          f"target={args.target_length}")

    # --- initialize beams with multi-temperature assignment ---
    bos = tokenizer.bos_token_id or tokenizer.eos_token_id or 0
    temps = args.temperatures
    beams_per_temp = args.initial_beams // len(temps)
    extra = args.initial_beams - beams_per_temp * len(temps)

    beams: list[BeamState] = []
    beam_id = 0
    for ti, temp in enumerate(temps):
        n = beams_per_temp + (1 if ti < extra else 0)
        for _ in range(n):
            beams.append(BeamState(
                tensor=torch.tensor([[bos]], dtype=torch.long),
                beam_id=beam_id,
                temperature=temp,
            ))
            beam_id += 1

    loss_stats = LossStats()
    t0 = time.time()

    # --- generation + pruning loop ---
    for round_idx in range(num_rounds):
        current_len = beams[0].tensor.shape[1]
        remaining = args.target_length - (current_len - 1)
        cs = min(args.chunk_size, remaining)
        if cs <= 0:
            break

        print(f"\n{'=' * 60}")
        print(f"Round {round_idx+1}/{num_rounds}: generate {cs} tokens "
              f"for {len(beams)} beams")

        # === Generate ===
        t_gen = time.time()
        model.eval()
        beams = generate_chunks_multitemp(
            model, tokenizer, beams, cs, args.gen_batch_size,
            args.seed + round_idx * 100000, args,
        )
        gen_time = time.time() - t_gen
        print(f"  Generation: {gen_time:.1f}s, beam length: "
              f"{beams[0].tensor.shape[1]} tokens")

        # === Score ===
        t_score = time.time()
        print(f"  Scoring {len(beams)} beams...")
        for i, beam in enumerate(beams):
            beam_gpu_tensor = beam.tensor.to(device)
            beam.tensor = beam_gpu_tensor.cpu()  # ensure CPU
            beams[i] = score_beam(
                model, capture,
                BeamState(tensor=beam_gpu_tensor, beam_id=beam.beam_id,
                          temperature=beam.temperature),
                args.target_length, args.position_bins,
                args.layer_weight, args.response_weight,
                args.position_weight, args.scalar_weight,
            )
            beams[i].tensor = beam.tensor  # restore CPU tensor
            del beam_gpu_tensor
            if (i+1) % 100 == 0 or i == 0 or (i+1) == len(beams):
                elapsed = time.time() - t_score
                print(f"    [{i+1}/{len(beams)}] ({elapsed:.1f}s)", flush=True)

        torch.cuda.empty_cache()

        # === Compute GEAS quality (self-calibrating) ===
        loss_stats = compute_loss_stats(beams)
        beams = apply_geas_quality(beams, loss_stats, args.loss_filter_z)

        qualities = [b.geas_quality for b in beams if b.features is not None]
        losses = [b.features.loss for b in beams if b.features is not None]
        print(f"  Loss stats: center={loss_stats.center:.4f} "
              f"scale={loss_stats.scale:.4f}")
        print(f"  GEAS quality: mean={np.mean(qualities):.4f} "
              f"min={np.min(qualities):.4f} max={np.max(qualities):.4f}")

        # === Prune ===
        keep_n = min(keep_schedule[round_idx], len(beams))
        beams = balanced_prune(beams, keep_n)

        # Report temp distribution after pruning
        temp_counts: dict[float, int] = defaultdict(int)
        for b in beams:
            temp_counts[b.temperature] += 1
        dist_str = " ".join(f"t{t:.2f}:{n}" for t, n in sorted(temp_counts.items()))
        print(f"  Kept {len(beams)} beams [{dist_str}]")

    # === Final: decode and logdet selection ===
    print(f"\n{'=' * 60}")
    print(f"Final: decoding {len(beams)} survivors")

    capture.close()

    final_scored: list[SampleFeatures] = []
    for beam in beams:
        if beam.features is None:
            continue
        token_ids = beam.tensor[0].tolist()
        text = tokenizer.decode(token_ids, skip_special_tokens=True,
                                clean_up_tokenization_spaces=False)
        sf = SampleFeatures(
            text=text,
            source=beam.features.source,
            candidate_id=beam.beam_id,
            token_count=beam.features.token_count,
            length_utilization=beam.features.length_utilization,
            mean_logprob=beam.features.mean_logprob,
            loss=beam.features.loss,
            total_strength=beam.features.total_strength,
            log_strength=beam.features.log_strength,
            layer_entropy_norm=beam.features.layer_entropy_norm,
            token_entropy_norm=beam.features.token_entropy_norm,
            quality_score=beam.geas_quality,
            layer_strengths=list(beam.features.layer_strengths),
            response_projection=list(beam.features.response_projection),
            position_profile=list(beam.features.position_profile),
            feature_vector=list(beam.features.feature_vector),
        )
        final_scored.append(sf)

    print(f"  {len(final_scored)} survivors with text")

    # --- greedy logdet selection ---
    selected, trace = greedy_logdet_select(
        final_scored, args.final_select, args.prior,
    )
    print(f"  Selected {len(selected)} by logdet")

    # --- safe text processing ---
    safe_margin = 4
    safe_selected: list[SampleFeatures] = []
    for sf in selected:
        ids = tokenizer(sf.text, truncation=False, add_special_tokens=True)["input_ids"]
        if len(ids) < args.seqlen:
            continue
        safe_ids = ids[:args.seqlen + safe_margin]
        safe_text = tokenizer.decode(safe_ids, skip_special_tokens=True)
        safe_selected.append(SampleFeatures(
            text=safe_text, source=sf.source, candidate_id=sf.candidate_id,
            token_count=sf.token_count, length_utilization=sf.length_utilization,
            mean_logprob=sf.mean_logprob, loss=sf.loss,
            total_strength=sf.total_strength, log_strength=sf.log_strength,
            layer_entropy_norm=sf.layer_entropy_norm,
            token_entropy_norm=sf.token_entropy_norm,
            quality_score=sf.quality_score,
            layer_strengths=list(sf.layer_strengths),
            response_projection=list(sf.response_projection),
            position_profile=list(sf.position_profile),
            feature_vector=list(sf.feature_vector),
        ))
    if len(safe_selected) < len(selected):
        print(f"  WARNING: {len(selected) - len(safe_selected)} dropped "
              f"(<{args.seqlen} tokens after re-tokenize)")
    selected = safe_selected

    # --- write individual selected texts ---
    sel_path = out_dir / "selected.jsonl"
    write_jsonl(sel_path, [s.to_json() for s in selected])

    # --- write scored cache ---
    scored_path = out_dir / "scored.jsonl"
    write_jsonl(scored_path, [s.to_json() for s in final_scored])

    # --- write individual packed (one text per line, no concat) ---
    indiv_path = out_dir / "individual_packed.jsonl"
    with indiv_path.open("w", encoding="utf-8") as f:
        for i, sf in enumerate(selected):
            f.write(json.dumps({"index": i, "text": sf.text},
                               ensure_ascii=False) + "\n")

    # --- concat into windows ---
    texts_ordered = [sf.text for sf in selected]
    windows = concat_texts_to_windows(
        tokenizer, texts_ordered, args.nwindows, args.seqlen,
    )
    concat_path = out_dir / "concat_packed.jsonl"
    with concat_path.open("w", encoding="utf-8") as f:
        for i, text in enumerate(windows):
            f.write(json.dumps({"index": i, "text": text},
                               ensure_ascii=False) + "\n")

    # --- verify AutoRound filter ---
    valid_indiv = sum(1 for sf in selected
                      if autoround_filter_passes(tokenizer, sf.text, args.seqlen))
    valid_concat = sum(1 for text in windows
                       if autoround_filter_passes(tokenizer, text, args.seqlen))
    print(f"\nAutoRound filter check:")
    print(f"  Individual: {valid_indiv}/{len(selected)} pass")
    print(f"  Concat windows: {valid_concat}/{len(windows)} pass")

    # --- metadata ---
    summary = summarize_feature_set(selected, args.prior)
    summary.update({
        "method": "GEAS",
        "model_intrinsic_seed": args.seed,
        "initial_beams": args.initial_beams,
        "final_select": args.final_select,
        "target_length": args.target_length,
        "chunk_size": args.chunk_size,
        "keep_ratio": args.keep_ratio,
        "min_keep": args.min_keep,
        "temperatures": args.temperatures,
        "keep_schedule": keep_schedule,
        "num_rounds": num_rounds,
        "survivors_before_logdet": len(final_scored),
        "autoround_valid_individual": valid_indiv,
        "autoround_valid_concat": valid_concat,
        "concat_windows": len(windows),
        "loss_stats": {"center": loss_stats.center, "scale": loss_stats.scale},
        "generation_params": {
            "top_k": args.top_k, "top_p": args.top_p,
            "repetition_penalty": args.repetition_penalty,
            "no_repeat_ngram_size": args.no_repeat_ngram_size,
        },
        "elapsed_seconds": time.time() - t0,
        "layer_prior_summary": summarize_layer_priors(layer_prior_summary),
    })
    meta_path = out_dir / "meta.json"
    meta_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8",
    )

    elapsed = time.time() - t0
    print(f"\nDone in {elapsed:.0f}s.")
    print(f"  {len(selected)} individual texts → {sel_path}")
    print(f"  {len(windows)} concat windows → {concat_path}")
    for key in ("mean_quality", "mean_log_strength", "normalized_logdet",
                "effective_rank", "mean_pairwise_cosine"):
        if key in summary:
            print(f"  {key}: {summary[key]:.4f}")


if __name__ == "__main__":
    main()
