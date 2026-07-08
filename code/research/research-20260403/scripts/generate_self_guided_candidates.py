#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from model_utils import load_tokenizer_and_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate data-free self-generated calibration candidates.")
    parser.add_argument("--model", required=True, help="Floating-point base model path.")
    parser.add_argument("--out-file", required=True, help="Output jsonl path.")
    parser.add_argument("--num-sequences", type=int, default=256, help="Number of exact-length sequences to keep.")
    parser.add_argument("--target-length", type=int, default=512, help="Exact number of non-special tokens per sequence.")
    parser.add_argument("--prefix-min", type=int, default=4, help="Minimum sampled prefix length.")
    parser.add_argument("--prefix-max", type=int, default=8, help="Maximum sampled prefix length.")
    parser.add_argument("--top-k", type=int, default=50, help="Top-k sampling for the random prefix stage.")
    parser.add_argument("--top-p", type=float, default=0.95, help="Top-p sampling for the random prefix stage.")
    parser.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature for the random prefix stage.")
    parser.add_argument("--repetition-penalty", type=float, default=1.05, help="Repetition penalty during greedy continuation.")
    parser.add_argument("--max-attempts", type=int, default=4096, help="Maximum generation attempts.")
    parser.add_argument("--seed", type=int, default=20260323, help="Random seed.")
    parser.add_argument("--device", default="cuda:0", help="Generation device.")
    parser.add_argument(
        "--dtype",
        default="bfloat16",
        choices=["float16", "bfloat16", "float32"],
        help="Model loading dtype.",
    )
    parser.add_argument(
        "--transformers-src",
        default=None,
        help="Optional local transformers source checkout used when the installed version lacks model support.",
    )
    parser.add_argument("--trust-remote-code", action="store_true", help="Enable trust_remote_code.")
    return parser.parse_args()


def get_dtype(name: str) -> torch.dtype:
    return getattr(torch, name)


def select_start_token(tokenizer: AutoTokenizer) -> int:
    for token_id in [tokenizer.bos_token_id, tokenizer.eos_token_id, tokenizer.pad_token_id]:
        if token_id is not None:
            return int(token_id)
    raise RuntimeError("Tokenizer does not define a usable start token.")


def block_special_tokens(logits: torch.Tensor, tokenizer: AutoTokenizer) -> torch.Tensor:
    special_ids = [token_id for token_id in tokenizer.all_special_ids if token_id is not None]
    if special_ids:
        logits[:, special_ids] = float("-inf")
    return logits


def top_p_filter(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    if top_p >= 1.0:
        return logits
    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
    sorted_probs = torch.softmax(sorted_logits, dim=-1)
    cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
    remove_mask = cumulative_probs > top_p
    remove_mask[..., 1:] = remove_mask[..., :-1].clone()
    remove_mask[..., 0] = False
    sorted_logits = sorted_logits.masked_fill(remove_mask, float("-inf"))
    filtered = torch.full_like(logits, float("-inf"))
    filtered.scatter_(dim=-1, index=sorted_indices, src=sorted_logits)
    return filtered


@torch.inference_mode()
def sample_prefix(
    model,
    tokenizer: AutoTokenizer,
    start_token_id: int,
    prefix_len: int,
    top_k: int,
    top_p: float,
    temperature: float,
) -> tuple[list[int], list[float]]:
    device = model.device
    input_ids = torch.tensor([[start_token_id]], device=device)
    generated: list[int] = []
    log_probs: list[float] = []
    past_key_values = None
    for _ in range(prefix_len):
        outputs = model(input_ids=input_ids, use_cache=True, past_key_values=past_key_values)
        logits = block_special_tokens(outputs.logits[:, -1, :], tokenizer)
        past_key_values = outputs.past_key_values
        logits = logits / max(temperature, 1e-6)
        if top_k > 0:
            values, _ = torch.topk(logits, k=min(top_k, logits.shape[-1]), dim=-1)
            threshold = values[:, -1].unsqueeze(-1)
            logits = torch.where(logits < threshold, torch.full_like(logits, float("-inf")), logits)
        logits = top_p_filter(logits, top_p)
        probs = torch.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        next_logprob = torch.log(probs.gather(dim=-1, index=next_token).clamp_min(1e-12))
        token_id = int(next_token.item())
        generated.append(token_id)
        log_probs.append(float(next_logprob.item()))
        input_ids = next_token
    return generated, log_probs


@torch.inference_mode()
def greedy_complete(
    model,
    tokenizer: AutoTokenizer,
    prefix_ids: list[int],
    target_length: int,
    repetition_penalty: float,
) -> list[int]:
    device = model.device
    input_ids = torch.tensor([prefix_ids], device=device)
    full_ids = prefix_ids[:]
    outputs = model(input_ids=input_ids, use_cache=True)
    past_key_values = outputs.past_key_values
    logits = block_special_tokens(outputs.logits[:, -1, :], tokenizer)
    while len(full_ids) < target_length:
        if repetition_penalty != 1.0:
            unique_ids = torch.tensor(sorted(set(full_ids)), device=device)
            logits[:, unique_ids] = logits[:, unique_ids] / repetition_penalty
        log_probs = F.log_softmax(logits, dim=-1)
        next_token = torch.argmax(log_probs, dim=-1, keepdim=True)
        full_ids.append(int(next_token.item()))
        outputs = model(input_ids=next_token, use_cache=True, past_key_values=past_key_values)
        past_key_values = outputs.past_key_values
        logits = block_special_tokens(outputs.logits[:, -1, :], tokenizer)
    return full_ids


@torch.inference_mode()
def compute_sequence_logprobs(model, token_ids: list[int]) -> tuple[float, float]:
    device = model.device
    input_ids = torch.tensor([token_ids], device=device)
    logits = model(input_ids=input_ids, use_cache=False).logits[:, :-1, :]
    log_probs = F.log_softmax(logits, dim=-1)
    target_ids = input_ids[:, 1:]
    token_log_probs = log_probs.gather(dim=-1, index=target_ids.unsqueeze(-1)).squeeze(-1)[0]
    if token_log_probs.numel() == 0:
        return 0.0, 0.0
    prefix_count = max(0, len(token_ids) - 1)
    return float(token_log_probs.mean().item()), float(token_log_probs[-1].item())


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    out_file = Path(args.out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    tokenizer, model = load_tokenizer_and_model(
        model_path=args.model,
        dtype=get_dtype(args.dtype),
        device=args.device,
        trust_remote_code=args.trust_remote_code,
        transformers_src=args.transformers_src,
    )

    start_token_id = select_start_token(tokenizer)
    accepted: list[dict[str, Any]] = []
    seen_sequences: set[tuple[int, ...]] = set()
    attempts = 0

    while len(accepted) < args.num_sequences and attempts < args.max_attempts:
        attempts += 1
        prefix_len = random.randint(args.prefix_min, args.prefix_max)
        prefix_ids, prefix_log_probs = sample_prefix(
            model,
            tokenizer,
            start_token_id,
            prefix_len,
            args.top_k,
            args.top_p,
            args.temperature,
        )
        full_ids = greedy_complete(
            model,
            tokenizer,
            prefix_ids,
            args.target_length,
            args.repetition_penalty,
        )
        key = tuple(full_ids)
        if key in seen_sequences:
            continue

        text = tokenizer.decode(full_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        retokenized = tokenizer(text, add_special_tokens=False).input_ids
        if len(retokenized) != args.target_length:
            continue
        if tuple(retokenized) in seen_sequences:
            continue

        sequence_logprob_mean, tail_logprob = compute_sequence_logprobs(model, retokenized)

        seen_sequences.add(tuple(retokenized))
        accepted.append(
            {
                "index": len(accepted),
                "text": text,
                "token_ids": retokenized,
                "num_tokens": len(retokenized),
                "prefix_length": prefix_len,
                "sampled_prefix_logprob_mean": float(sum(prefix_log_probs) / max(len(prefix_log_probs), 1)),
                "greedy_logprob_mean": sequence_logprob_mean,
                "sequence_logprob_mean": sequence_logprob_mean,
                "tail_logprob": tail_logprob,
                "attempt": attempts,
            }
        )
        if len(accepted) % 16 == 0:
            print(f"accepted {len(accepted)}/{args.num_sequences} sequences after {attempts} attempts", flush=True)

    if len(accepted) < args.num_sequences:
        raise RuntimeError(
            f"Only generated {len(accepted)} valid sequences after {attempts} attempts, expected {args.num_sequences}."
        )

    with out_file.open("w", encoding="utf-8") as handle:
        for row in accepted:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    metadata = {
        "model": args.model,
        "num_sequences": len(accepted),
        "target_length": args.target_length,
        "seed": args.seed,
        "prefix_min": args.prefix_min,
        "prefix_max": args.prefix_max,
        "top_k": args.top_k,
        "top_p": args.top_p,
        "temperature": args.temperature,
        "repetition_penalty": args.repetition_penalty,
        "attempts": attempts,
        "mean_sequence_logprob": float(sum(row["sequence_logprob_mean"] for row in accepted) / len(accepted)),
    }
    out_file.with_suffix(out_file.suffix + ".meta.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()