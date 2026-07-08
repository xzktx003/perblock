#!/usr/bin/env python3
"""Hidden-state similarity analysis for Band-RKL layer selection (research_0626).

For each calibration set, run the **FP** model once, hook the output of every
transformer block (the hidden state *after* the residual connection), and
measure how similar each block's output hidden states are to the **last block's**
output hidden states. Layers whose post-residual hidden states are most
cosine-similar to the last block's output are selected as "band layers" and
will use the Band-RKL loss (via RMSNorm + lm_head projection) during
quantization; other middle layers keep the LALW+ALS loss.

This replaces the earlier weight-similarity approach: hidden-state similarity
is *activation-based* and therefore *calibration-set dependent*, so each calib
set gets its own band-layer selection.

Usage::

    python analyze_hiddenstate_similarity.py --model /data01/datasets/Qwen3-8B \
        --dataset NeelNanda/pile-10k --output-name hiddenstate_sim_pile \
        --device-map 0 --trust-remote-code --force-llm-mode
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
RESEARCH_0626 = Path(__file__).resolve().parents[1]
LEGACY_SCRIPT_DIR = WORKSPACE_ROOT / "research" / "research-20260403" / "scripts"
SCRIPT_DIR = Path(__file__).resolve().parent

for p in (WORKSPACE_ROOT, LEGACY_SCRIPT_DIR, SCRIPT_DIR):
    p_str = str(p)
    if p_str not in sys.path:
        sys.path.insert(0, p_str)


def get_argv_value(flag: str) -> str | None:
    if flag not in sys.argv:
        return None
    index = sys.argv.index(flag)
    if index + 1 >= len(sys.argv):
        raise ValueError(f"{flag} requires an argument")
    return sys.argv[index + 1]


def maybe_enable_transformers_source():
    from model_utils import enable_transformers_source, read_model_type
    transformers_src = get_argv_value("--transformers-src")
    model_path = get_argv_value("--model")
    if not transformers_src and model_path:
        model_type = read_model_type(model_path)
        if model_type in {"qwen3", "qwen3_5"}:
            for candidate in (
                WORKSPACE_ROOT / "research" / "research-20260406" / "third_party" / "transformers_main",
                WORKSPACE_ROOT / "research" / "research-20260403" / "third_party" / "transformers_main",
            ):
                if candidate.exists():
                    transformers_src = str(candidate)
                    break
    enable_transformers_source(transformers_src)


maybe_enable_transformers_source()

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from auto_round.calib_dataset import get_dataset  # noqa: E402


def _block_cosine_sim(h_a: torch.Tensor, h_b: torch.Tensor, mask: torch.Tensor) -> float:
    """Mean cosine similarity over valid (non-pad) tokens between two [n, seq, dim] tensors."""
    a = h_a.float().reshape(-1, h_a.shape[-1])
    b = h_b.float().reshape(-1, h_b.shape[-1])
    m = mask.reshape(-1).bool()
    a = a[m]
    b = b[m]
    a_norm = a.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    b_norm = b.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    cos = (a / a_norm * b / b_norm).sum(dim=-1)
    return float(cos.mean().item())


@torch.inference_mode()
def collect_block_hidden_states(
    model, dataset, last_block_idx: int, device: str, bs: int = 8
) -> tuple[dict[int, torch.Tensor], torch.Tensor]:
    """Forward the FP model on the calib set, record each block's output hidden states.

    Returns:
        block_hidden: {block_idx: [n_total, dim]} concatenated over all batches
        attention_mask_flat: [n_total] flattened mask
    """
    n_blocks = last_block_idx + 1
    block_hidden: dict[int, list[torch.Tensor]] = {i: [] for i in range(n_blocks)}
    mask_chunks: list[torch.Tensor] = []

    # Register forward hooks on each transformer block.
    handles = []
    captured: dict[int, torch.Tensor] = {}

    def make_hook(idx: int):
        def _hook(_module, _inputs, output):
            # Qwen3 block output is a tuple; hidden states are output[0].
            h = output[0] if isinstance(output, tuple) else output
            captured[idx] = h.detach()
        return _hook

    layers = model.model.layers
    for i, layer in enumerate(layers):
        handles.append(layer.register_forward_hook(make_hook(i)))

    try:
        for i in range(0, len(dataset), bs):
            batch = dataset[i : i + bs]
            input_ids = torch.stack(
                [t if isinstance(t, torch.Tensor) else torch.tensor(t) for t in batch["input_ids"]], dim=0
            ).to(device)
            attn = torch.stack(
                [t if isinstance(t, torch.Tensor) else torch.tensor(t) for t in batch["attention_mask"]], dim=0
            ).to(device)
            model(input_ids=input_ids, attention_mask=attn, use_cache=False)
            for idx in range(n_blocks):
                h = captured.get(idx)
                if h is None:
                    continue
                # h: [bs, seq, dim] -> flatten to [bs*seq, dim] after applying mask
                m = attn.reshape(-1).bool()
                block_hidden[idx].append(h.reshape(-1, h.shape[-1]).cpu()[m.cpu()])
            mask_chunks.append(attn.reshape(-1).cpu())
            captured.clear()
    finally:
        for h in handles:
            h.remove()

    block_hidden_cat = {i: torch.cat(v, dim=0) for i, v in block_hidden.items() if v}
    mask_cat = torch.cat(mask_chunks, dim=0)
    return block_hidden_cat, mask_cat


def compute_hiddenstate_similarity(
    block_hidden: dict[int, torch.Tensor], last_block_idx: int
) -> dict:
    """Cosine similarity of each block's hidden states to the last block's hidden states."""
    ref = block_hidden[last_block_idx].float()
    ref_norm = ref.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    ref_unit = ref / ref_norm

    layer_sim = {}
    for idx, h in block_hidden.items():
        if idx == last_block_idx:
            cos = 1.0
        else:
            hf = h.float()
            # Align rows (same mask applied, counts should match).
            n = min(ref_unit.shape[0], hf.shape[0])
            h_norm = hf[:n].norm(dim=-1, keepdim=True).clamp_min(1e-8)
            cos = float((ref_unit[:n] * hf[:n] / h_norm).sum(dim=-1).mean().item())
        block_name = f"model.layers.{idx}"
        layer_sim[block_name] = {
            "block_index": idx,
            "cos_hiddenstate": cos,
            "n_tokens": int(h.shape[0]),
        }
    return {"last_layer_key": f"model.layers.{last_block_idx}", "layer_similarity": layer_sim}


def rank_layers(sim_data: dict, topk: int = 2, exclude_last: bool = True) -> list[dict]:
    items = []
    last_key = sim_data["last_layer_key"]
    for key, info in sim_data["layer_similarity"].items():
        if exclude_last and key == last_key:
            continue
        items.append({"block_name": key, "cos_hiddenstate": info["cos_hiddenstate"]})
    items.sort(key=lambda x: x["cos_hiddenstate"], reverse=True)
    if topk > 0:
        items = items[:topk]
    return items


def plot_similarity(sim_data: dict, out_path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    last_key = sim_data["last_layer_key"]
    items = sorted(sim_data["layer_similarity"].values(), key=lambda x: x["block_index"])
    idxs = [it["block_index"] for it in items]
    cos = [it["cos_hiddenstate"] for it in items]
    last_idx = sim_data["layer_similarity"][last_key]["block_index"]

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(idxs, cos, "-o", ms=4, lw=1.2)
    ax.axvline(last_idx, color="red", ls="--", alpha=0.6, label=f"last block (L{last_idx})")
    ax.set_xlabel("Block index")
    ax.set_ylabel("Cosine similarity of post-residual hidden states to last block")
    ax.set_title("Hidden-state similarity to last block (per calibration set)")
    ax.set_ylim(min(cos) - 0.02, 1.02)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(description="Hidden-state similarity analysis (research_0626)")
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", required=True, help="Same dataset spec as auto_round --dataset")
    parser.add_argument("--output-name", required=True, help="Name stem for output JSON/PNG")
    parser.add_argument("--results-dir", default=None, help="Default: research_0626/results")
    parser.add_argument("--last-block", default="model.layers.35")
    parser.add_argument("--seqlen", type=int, default=512)
    parser.add_argument("--nsamples", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device-map", default="0")
    parser.add_argument("--sim-topk", type=int, default=2)
    parser.add_argument("--dtype", default="fp16", choices=("fp16", "bf16", "fp32"))
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--force-llm-mode", action="store_true")
    parser.add_argument("--transformers-src", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    last_idx = int(args.last_block.split(".")[-1])
    # Normalize device: CUDA_VISIBLE_DEVICES makes the chosen GPU visible as cuda:0,
    # so a numeric device_map "0" -> "cuda:0".
    raw_device = args.device_map
    device = f"cuda:{raw_device}" if raw_device.isdigit() else raw_device

    results_dir = Path(args.results_dir) if args.results_dir else (RESEARCH_0626 / "results")
    results_dir.mkdir(parents=True, exist_ok=True)

    print(f"[HS-Sim] Loading tokenizer & model from {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[args.dtype]
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=dtype, device_map=device,
        trust_remote_code=args.trust_remote_code,
    )
    model.eval()

    print(f"[HS-Sim] Preparing calib dataset: {args.dataset} (nsamples={args.nsamples}, seqlen={args.seqlen})")
    dataset = get_dataset(
        tokenizer, seqlen=args.seqlen, dataset_name=args.dataset,
        seed=args.seed, nsamples=args.nsamples,
    )
    print(f"[HS-Sim] Dataset size: {len(dataset)}")

    print(f"[HS-Sim] Collecting block hidden states (n_blocks={last_idx+1})...")
    block_hidden, mask = collect_block_hidden_states(
        model, dataset, last_block_idx=last_idx, device=device, bs=args.batch_size
    )
    print(f"[HS-Sim] Collected {mask.numel()} tokens total.")

    print("[HS-Sim] Computing cosine similarity to last block...")
    sim_data = compute_hiddenstate_similarity(block_hidden, last_block_idx=last_idx)

    topk = rank_layers(sim_data, topk=args.sim_topk, exclude_last=True)
    sim_data["topk_most_similar"] = topk
    sim_data["sim_topk"] = args.sim_topk
    sim_data["dataset"] = args.dataset
    sim_data["model"] = args.model

    json_path = results_dir / f"{args.output_name}.json"
    json_path.write_text(json.dumps(sim_data, indent=2, ensure_ascii=False) + "\n")
    print(f"[HS-Sim] Saved similarity JSON -> {json_path}")

    png_path = results_dir / f"{args.output_name}.png"
    plot_similarity(sim_data, png_path)
    print(f"[HS-Sim] Saved plot -> {png_path}")

    print("\n=== Ranking (most similar to last block) ===")
    for r in rank_layers(sim_data, topk=0, exclude_last=True):
        print(f"  {r['block_name']:20s}  cos={r['cos_hiddenstate']:.4f}")
    print(f"\nTop-{args.sim_topk} band middle layers: {[r['block_name'] for r in topk]}")

    del model
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
