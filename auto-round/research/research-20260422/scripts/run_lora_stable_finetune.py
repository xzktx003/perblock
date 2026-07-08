#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
from functools import lru_cache
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, TaskType, get_peft_model
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset

SCRIPT_DIR = Path(__file__).resolve().parent
RESEARCH_ROOT = SCRIPT_DIR.parent.parent
LEGACY_SCRIPT_DIR = RESEARCH_ROOT / "research-20260406" / "scripts"
if str(LEGACY_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(LEGACY_SCRIPT_DIR))

from model_utils import load_tokenizer_and_model


TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def disable_broken_awq_dispatch() -> None:
    # PEFT will probe AWQ adapters whenever the awq package is installed.
    # In calib_bench, awq is present but incompatible with the pinned transformers version,
    # so we disable that optional branch for these research scripts.
    import peft.import_utils as peft_import_utils

    @lru_cache(maxsize=None)
    def awq_unavailable() -> bool:
        return False

    peft_import_utils.is_auto_awq_available = awq_unavailable
    try:
        import peft.tuners.lora.awq as peft_lora_awq

        peft_lora_awq.is_auto_awq_available = awq_unavailable
    except Exception:
        pass


@dataclass
class StabilityState:
    stable: bool
    stable_checks: int
    last_relative_improvement: float
    previous_window_mean: float
    current_window_mean: float


@dataclass
class ProbeState:
    requested_mode: str
    resolved_mode: str
    fallback_triggered: bool
    probe_attempted: bool
    probe_batch_size: int
    probe_max_seq_len: int
    probe_loss: float | None
    probe_peak_memory_gib: float | None
    oom_message: str | None


class TokenizedTextDataset(Dataset):
    def __init__(self, records: list[dict[str, list[int]]]) -> None:
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        return self.records[index]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stable finetuning for one dataset in the 20260422 study.")
    parser.add_argument("--base-model", required=True, help="Base model path, e.g. /data01/datasets/Qwen3-8B")
    parser.add_argument("--dataset-name", required=True, help="Short dataset name.")
    parser.add_argument("--dataset-path", required=True, help="Path to a JSONL dataset with a text field.")
    parser.add_argument("--output-dir", required=True, help="Run output directory.")
    parser.add_argument("--device", default="cuda:5", help="Single-device training target.")
    parser.add_argument("--dtype", default="bfloat16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--transformers-src", default=None)
    parser.add_argument("--seed", type=int, default=20260422)
    parser.add_argument("--max-samples", type=int, default=128)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--micro-batch-size", type=int, default=1)
    parser.add_argument("--grad-accum-steps", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=120)
    parser.add_argument("--min-steps", type=int, default=60)
    parser.add_argument("--stability-window", type=int, default=12)
    parser.add_argument("--stability-check-interval", type=int, default=4)
    parser.add_argument("--stability-patience", type=int, default=3)
    parser.add_argument("--stability-tolerance", type=float, default=0.01)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--tuning-mode", default="auto", choices=["auto", "full", "lora"])
    parser.add_argument("--probe-only", action="store_true", help="Only resolve the tuning mode and write probe metadata.")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_jsonl_texts(path: Path, max_samples: int) -> list[str]:
    texts: list[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            text = row.get("text")
            if isinstance(text, str) and text.strip():
                texts.append(text.strip())
            if len(texts) >= max_samples:
                break
    if not texts:
        raise RuntimeError(f"No usable text rows in {path}")
    return texts


def tokenize_texts(tokenizer: Any, texts: list[str], max_length: int) -> list[dict[str, list[int]]]:
    records: list[dict[str, list[int]]] = []
    for text in texts:
        encoded = tokenizer(text, truncation=True, max_length=max_length, add_special_tokens=True)
        input_ids = encoded["input_ids"]
        attention_mask = encoded.get("attention_mask")
        if len(input_ids) < 2:
            continue
        if attention_mask is None:
            attention_mask = [1] * len(input_ids)
        records.append({"input_ids": input_ids, "attention_mask": attention_mask})
    if not records:
        raise RuntimeError("No tokenized records survived preprocessing.")
    return records


def collate_tokenized_batch(batch: list[dict[str, list[int]]], pad_token_id: int) -> dict[str, torch.Tensor]:
    max_len = max(len(item["input_ids"]) for item in batch)
    input_ids = []
    attention_mask = []
    labels = []
    for item in batch:
        ids = list(item["input_ids"])
        mask = list(item["attention_mask"])
        pad_len = max_len - len(ids)
        ids = ids + [pad_token_id] * pad_len
        mask = mask + [0] * pad_len
        batch_labels = [token if keep else -100 for token, keep in zip(ids, mask)]
        input_ids.append(ids)
        attention_mask.append(mask)
        labels.append(batch_labels)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


def build_dataloader(dataset: TokenizedTextDataset, tokenizer: Any, batch_size: int, seed: int) -> DataLoader:
    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        raise RuntimeError("Tokenizer is missing pad_token_id.")

    generator = torch.Generator()
    generator.manual_seed(seed)

    def collate_fn(batch: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        return collate_tokenized_batch(batch, pad_token_id)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        generator=generator,
        drop_last=False,
    )


def build_model(args: argparse.Namespace, tuning_mode: str) -> tuple[Any, Any]:
    disable_broken_awq_dispatch()
    dtype = getattr(torch, args.dtype)
    tokenizer, model = load_tokenizer_and_model(
        model_path=args.base_model,
        dtype=dtype,
        device=args.device,
        trust_remote_code=args.trust_remote_code,
        transformers_src=args.transformers_src,
    )
    model.config.use_cache = False
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    if tuning_mode == "lora":
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            target_modules=TARGET_MODULES,
        )
        model = get_peft_model(model, lora_config)
    elif tuning_mode != "full":
        raise ValueError(f"Unsupported tuning mode: {tuning_mode}")

    model.train()
    return tokenizer, model


def resolve_device_index(device: str) -> int | None:
    if not device.startswith("cuda"):
        return None
    if ":" not in device:
        return 0
    return int(device.split(":", 1)[1])


def clear_cuda_memory(device_index: int | None) -> None:
    gc.collect()
    if device_index is None or not torch.cuda.is_available():
        return
    torch.cuda.empty_cache()


def resolve_base_model_path(model_path: str) -> str:
    candidate = Path(model_path).expanduser().resolve(strict=False)
    if candidate.exists():
        return str(candidate)

    model_name = candidate.name
    fallback_roots = [
        Path("/data01/home/chenzx/model"),
        Path("/data01/datasets"),
    ]
    for root in fallback_roots:
        fallback = root / model_name
        if fallback.exists():
            return str(fallback.resolve())

    return str(candidate)


def is_cuda_oom(error: BaseException) -> bool:
    cuda_oom_type = getattr(torch.cuda, "OutOfMemoryError", None)
    if cuda_oom_type is not None and isinstance(error, cuda_oom_type):
        return True
    return "out of memory" in str(error).lower()


def build_probe_batch(tokenized_records: list[dict[str, list[int]]], tokenizer: Any, batch_size: int, device: str) -> tuple[dict[str, torch.Tensor], int]:
    if tokenizer.pad_token_id is None:
        raise RuntimeError("Tokenizer is missing pad_token_id.")
    probe_records = sorted(tokenized_records, key=lambda item: len(item["input_ids"]), reverse=True)[:batch_size]
    if not probe_records:
        raise RuntimeError("No tokenized records are available for the finetuning probe.")
    batch = collate_tokenized_batch(probe_records, tokenizer.pad_token_id)
    return ({key: value.to(device) for key, value in batch.items()}, max(len(item["input_ids"]) for item in probe_records))


def probe_full_finetune_capacity(
    args: argparse.Namespace,
    tokenizer: Any,
    model: Any,
    tokenized_records: list[dict[str, list[int]]],
) -> ProbeState:
    batch, probe_max_seq_len = build_probe_batch(tokenized_records, tokenizer, args.micro_batch_size, args.device)
    device_index = resolve_device_index(args.device)
    optimizer = AdamW([parameter for parameter in model.parameters() if parameter.requires_grad], lr=args.learning_rate, weight_decay=args.weight_decay)
    if device_index is not None:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device_index)
    try:
        model.zero_grad(set_to_none=True)
        outputs = model(**batch, use_cache=False)
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        model.zero_grad(set_to_none=True)
        probe_peak_memory_gib = None if device_index is None else torch.cuda.max_memory_allocated(device_index) / (1024 ** 3)
        return ProbeState(
            requested_mode=args.tuning_mode,
            resolved_mode="full",
            fallback_triggered=False,
            probe_attempted=True,
            probe_batch_size=int(batch["input_ids"].shape[0]),
            probe_max_seq_len=probe_max_seq_len,
            probe_loss=float(loss.detach().float().item()),
            probe_peak_memory_gib=probe_peak_memory_gib,
            oom_message=None,
        )
    except RuntimeError as error:
        if not is_cuda_oom(error):
            raise
        model.zero_grad(set_to_none=True)
        optimizer.zero_grad(set_to_none=True)
        probe_peak_memory_gib = None if device_index is None else torch.cuda.max_memory_allocated(device_index) / (1024 ** 3)
        return ProbeState(
            requested_mode=args.tuning_mode,
            resolved_mode="lora",
            fallback_triggered=True,
            probe_attempted=True,
            probe_batch_size=int(batch["input_ids"].shape[0]),
            probe_max_seq_len=probe_max_seq_len,
            probe_loss=None,
            probe_peak_memory_gib=probe_peak_memory_gib,
            oom_message=str(error),
        )
    finally:
        del optimizer
        del batch


def prepare_training_run(args: argparse.Namespace, texts: list[str]) -> tuple[Any, Any, list[dict[str, list[int]]], ProbeState]:
    device_index = resolve_device_index(args.device)
    default_probe = ProbeState(
        requested_mode=args.tuning_mode,
        resolved_mode=args.tuning_mode,
        fallback_triggered=False,
        probe_attempted=False,
        probe_batch_size=0,
        probe_max_seq_len=0,
        probe_loss=None,
        probe_peak_memory_gib=None,
        oom_message=None,
    )

    if args.tuning_mode in {"full", "lora"}:
        tokenizer, model = build_model(args, args.tuning_mode)
        tokenized_records = tokenize_texts(tokenizer, texts, args.max_length)
        return tokenizer, model, tokenized_records, default_probe

    try:
        tokenizer, model = build_model(args, "full")
        tokenized_records = tokenize_texts(tokenizer, texts, args.max_length)
        probe_state = probe_full_finetune_capacity(args, tokenizer, model, tokenized_records)
        del model
        clear_cuda_memory(device_index)
        tokenizer, model = build_model(args, probe_state.resolved_mode)
        return tokenizer, model, tokenized_records, probe_state
    except RuntimeError as error:
        if not is_cuda_oom(error):
            raise
        clear_cuda_memory(device_index)
        tokenizer, model = build_model(args, "lora")
        tokenized_records = tokenize_texts(tokenizer, texts, args.max_length)
        probe_state = ProbeState(
            requested_mode=args.tuning_mode,
            resolved_mode="lora",
            fallback_triggered=True,
            probe_attempted=True,
            probe_batch_size=0,
            probe_max_seq_len=0,
            probe_loss=None,
            probe_peak_memory_gib=None,
            oom_message=str(error),
        )
        return tokenizer, model, tokenized_records, probe_state


def linear_warmup_scale(step: int, warmup_steps: int) -> float:
    if warmup_steps <= 0:
        return 1.0
    return min((step + 1) / warmup_steps, 1.0)


def evaluate_stability(step_losses: list[float], args: argparse.Namespace, step: int, current_stable_checks: int) -> StabilityState:
    window = args.stability_window
    if step < args.min_steps:
        return StabilityState(False, current_stable_checks, math.inf, math.nan, math.nan)
    if step % args.stability_check_interval != 0:
        return StabilityState(False, current_stable_checks, math.inf, math.nan, math.nan)
    if len(step_losses) < 2 * window:
        return StabilityState(False, current_stable_checks, math.inf, math.nan, math.nan)

    previous_window = step_losses[-2 * window : -window]
    current_window = step_losses[-window:]
    previous_mean = sum(previous_window) / window
    current_mean = sum(current_window) / window
    relative_improvement = (previous_mean - current_mean) / max(abs(previous_mean), 1e-12)

    if relative_improvement < args.stability_tolerance:
        current_stable_checks += 1
    else:
        current_stable_checks = 0

    return StabilityState(
        stable=current_stable_checks >= args.stability_patience,
        stable_checks=current_stable_checks,
        last_relative_improvement=relative_improvement,
        previous_window_mean=previous_mean,
        current_window_mean=current_mean,
    )


def build_run_metadata(
    args: argparse.Namespace,
    output_dir: Path,
    requested_base_model: str,
    resolved_base_model: str,
    texts: list[str],
    tokenized_records: list[dict[str, list[int]]],
    probe_state: ProbeState,
    optimizer_step: int,
    step_losses: list[float],
    peak_memory_gib: float | None,
    trainable_param_count: int,
    total_param_count: int,
    final_stability_state: StabilityState,
    artifact_dir: Path | None,
) -> dict[str, Any]:
    loss_tail = step_losses[-args.stability_window :] if step_losses else []
    resolved_mode = probe_state.resolved_mode

    return {
        "dataset_name": args.dataset_name,
        "dataset_path": str(Path(args.dataset_path).resolve()),
        "requested_base_model": requested_base_model,
        "base_model": resolved_base_model,
        "output_dir": str(output_dir.resolve()),
        "adapter_dir": str(artifact_dir.resolve()) if resolved_mode == "lora" and artifact_dir is not None else None,
        "model_dir": str(artifact_dir.resolve()) if resolved_mode == "full" and artifact_dir is not None else None,
        "requested_tuning_mode": args.tuning_mode,
        "resolved_tuning_mode": resolved_mode,
        "num_texts": len(texts),
        "num_tokenized_records": len(tokenized_records),
        "optimizer_steps": optimizer_step,
        "max_steps": args.max_steps,
        "stopped_for_stability": bool(final_stability_state.stable),
        "stable_checks": final_stability_state.stable_checks,
        "last_relative_improvement": final_stability_state.last_relative_improvement,
        "previous_window_mean": final_stability_state.previous_window_mean,
        "current_window_mean": final_stability_state.current_window_mean,
        "final_step_loss": step_losses[-1] if step_losses else math.nan,
        "last_window_mean_loss": sum(loss_tail) / len(loss_tail) if loss_tail else math.nan,
        "peak_memory_gib": peak_memory_gib,
        "trainable_param_count": trainable_param_count,
        "total_param_count": total_param_count,
        "trainable_param_ratio": trainable_param_count / max(total_param_count, 1),
        "target_modules": TARGET_MODULES if resolved_mode == "lora" else [],
        "probe": asdict(probe_state),
        "runtime": {
            "device": args.device,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        },
        "hyperparameters": {
            "seed": args.seed,
            "max_length": args.max_length,
            "micro_batch_size": args.micro_batch_size,
            "grad_accum_steps": args.grad_accum_steps,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "warmup_steps": args.warmup_steps,
            "min_steps": args.min_steps,
            "stability_window": args.stability_window,
            "stability_check_interval": args.stability_check_interval,
            "stability_patience": args.stability_patience,
            "stability_tolerance": args.stability_tolerance,
            "gradient_checkpointing": args.gradient_checkpointing,
            "lora_r": args.lora_r,
            "lora_alpha": args.lora_alpha,
            "lora_dropout": args.lora_dropout,
        },
    }


def train_one_run(args: argparse.Namespace) -> dict[str, Any]:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    seed_everything(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    requested_base_model = args.base_model
    args.base_model = resolve_base_model_path(args.base_model)

    texts = read_jsonl_texts(Path(args.dataset_path), args.max_samples)
    tokenizer, model, tokenized_records, probe_state = prepare_training_run(args, texts)
    if args.probe_only:
        summary = build_run_metadata(
            args=args,
            output_dir=output_dir,
            requested_base_model=requested_base_model,
            resolved_base_model=args.base_model,
            texts=texts,
            tokenized_records=tokenized_records,
            probe_state=probe_state,
            optimizer_step=0,
            step_losses=[],
            peak_memory_gib=None,
            trainable_param_count=0,
            total_param_count=0,
            final_stability_state=StabilityState(False, 0, math.inf, math.nan, math.nan),
            artifact_dir=None,
        )
        (output_dir / "probe_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        return summary

    dataset = TokenizedTextDataset(tokenized_records)
    dataloader = build_dataloader(dataset, tokenizer, args.micro_batch_size, args.seed)

    trainable_params = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = AdamW(trainable_params, lr=args.learning_rate, weight_decay=args.weight_decay)

    trainable_param_count = sum(parameter.numel() for parameter in trainable_params)
    total_param_count = sum(parameter.numel() for parameter in model.parameters())

    device_index = resolve_device_index(args.device)
    if device_index is not None:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device_index)

    step_losses: list[float] = []
    micro_losses: list[float] = []
    learning_rates: list[float] = []
    stable_checks = 0
    final_stability_state = StabilityState(False, 0, math.inf, math.nan, math.nan)
    optimizer_step = 0
    dataloader_iter = iter(dataloader)

    optimizer.zero_grad(set_to_none=True)

    while optimizer_step < args.max_steps:
        accumulated_loss = 0.0
        for _ in range(args.grad_accum_steps):
            try:
                batch = next(dataloader_iter)
            except StopIteration:
                dataloader_iter = iter(dataloader)
                batch = next(dataloader_iter)

            batch = {key: value.to(args.device) for key, value in batch.items()}
            outputs = model(**batch, use_cache=False)
            raw_loss = outputs.loss
            loss = raw_loss / args.grad_accum_steps
            loss.backward()

            micro_loss_value = float(raw_loss.detach().float().item())
            micro_losses.append(micro_loss_value)
            accumulated_loss += micro_loss_value

        warmup_scale = linear_warmup_scale(optimizer_step, args.warmup_steps)
        current_lr = args.learning_rate * warmup_scale
        for group in optimizer.param_groups:
            group["lr"] = current_lr

        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        optimizer_step += 1
        mean_step_loss = accumulated_loss / args.grad_accum_steps
        step_losses.append(mean_step_loss)
        learning_rates.append(current_lr)

        final_stability_state = evaluate_stability(step_losses, args, optimizer_step, stable_checks)
        stable_checks = final_stability_state.stable_checks

        if final_stability_state.stable:
            break

    artifact_dir = output_dir / ("adapter" if probe_state.resolved_mode == "lora" else "model")
    model.save_pretrained(artifact_dir)
    tokenizer.save_pretrained(output_dir / "tokenizer")

    peak_memory_gib = None
    if device_index is not None:
        peak_memory_gib = torch.cuda.max_memory_allocated(device_index) / (1024 ** 3)

    training_summary = build_run_metadata(
        args=args,
        output_dir=output_dir,
        requested_base_model=requested_base_model,
        resolved_base_model=args.base_model,
        texts=texts,
        tokenized_records=tokenized_records,
        probe_state=probe_state,
        optimizer_step=optimizer_step,
        step_losses=step_losses,
        peak_memory_gib=peak_memory_gib,
        trainable_param_count=trainable_param_count,
        total_param_count=total_param_count,
        final_stability_state=final_stability_state,
        artifact_dir=artifact_dir,
    )

    (output_dir / "training_summary.json").write_text(
        json.dumps(training_summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (output_dir / "loss_history.json").write_text(
        json.dumps({"step_losses": step_losses, "micro_losses": micro_losses, "learning_rates": learning_rates}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return training_summary


def main() -> None:
    args = parse_args()
    summary = train_one_run(args)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()