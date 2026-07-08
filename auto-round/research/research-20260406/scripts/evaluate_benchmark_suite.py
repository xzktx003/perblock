#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from model_utils import build_device_map, enable_transformers_source, load_tokenizer_and_model, prepare_tokenizer


WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate FP, AutoRound, and GPTQModel checkpoints on the local benchmark suite.")
    parser.add_argument(
        "--suite-dir",
        default="research/research-20260403/data/benchmark_suite",
        help="Directory containing suite_manifest.json and per-task JSONL files.",
    )
    parser.add_argument(
        "--model-spec",
        action="append",
        required=True,
        help="Model spec in the form name|loader|path where loader is hf or gptqmodel.",
    )
    parser.add_argument("--out-file", required=True, help="Output json path.")
    parser.add_argument("--device", default="cuda:0", help="Execution device.")
    parser.add_argument(
        "--dtype",
        default="bfloat16",
        choices=["float16", "bfloat16", "float32"],
        help="Model loading dtype for non-GPTQ checkpoints.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=128, help="Maximum new tokens for generative tasks.")
    parser.add_argument("--transformers-src", default=None, help="Optional local transformers source checkout.")
    parser.add_argument("--trust-remote-code", action="store_true", help="Enable trust_remote_code.")
    return parser.parse_args()


def parse_model_specs(specs: list[str]) -> list[dict[str, str]]:
    parsed: list[dict[str, str]] = []
    for spec in specs:
        parts = spec.split("|", 2)
        if len(parts) != 3:
            raise ValueError(f"Invalid model spec: {spec}")
        name, loader, path = (part.strip() for part in parts)
        if loader not in {"hf", "gptqmodel"}:
            raise ValueError(f"Unsupported loader '{loader}' in spec: {spec}")
        parsed.append({"name": name, "loader": loader, "path": path})
    return parsed


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_suite(suite_dir: str | Path) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    suite_root = Path(suite_dir)
    manifest = json.loads((suite_root / "suite_manifest.json").read_text(encoding="utf-8"))
    tasks = {task["name"]: read_jsonl(suite_root / f"{task['name']}.jsonl") for task in manifest["tasks"]}
    return manifest, tasks


def extract_last_number(text: str) -> str | None:
    matches = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    if not matches:
        return None
    return matches[-1].replace(",", "")


def primary_device(model: torch.nn.Module) -> torch.device:
    return next(model.parameters()).device


@torch.inference_mode()
def score_candidates(model, tokenizer, prompt: str, labels: list[str]) -> dict[str, float]:
    device = primary_device(model)
    candidates = [f" {label}" for label in labels]
    prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
    encodings = tokenizer(
        [prompt + candidate for candidate in candidates],
        add_special_tokens=False,
        return_tensors="pt",
        padding=True,
    )
    input_ids = encodings["input_ids"].to(device)
    attention_mask = encodings["attention_mask"].to(device)
    logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
    log_probs = F.log_softmax(logits[:, :-1, :], dim=-1)
    target_ids = input_ids[:, 1:]
    token_log_probs = log_probs.gather(dim=-1, index=target_ids.unsqueeze(-1)).squeeze(-1)
    scores: dict[str, float] = {}
    for row_index, label in enumerate(labels):
        seq_len = int(attention_mask[row_index].sum().item())
        choice_token_start = max(len(prompt_ids) - 1, 0)
        choice_token_end = seq_len - 1
        if choice_token_end <= choice_token_start:
            scores[label] = float("-inf")
            continue
        scores[label] = float(token_log_probs[row_index, choice_token_start:choice_token_end].mean().item())
    return scores


@torch.inference_mode()
def generate_text(model, tokenizer, prompt: str, max_new_tokens: int) -> str:
    device = primary_device(model)
    encoding = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    input_ids = encoding["input_ids"].to(device)
    attention_mask = encoding.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)
    generated = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        do_sample=False,
        max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    completion = generated[0, input_ids.shape[1] :]
    return tokenizer.decode(completion, skip_special_tokens=True, clean_up_tokenization_spaces=False)


def load_model_for_eval(
    model_spec: dict[str, str],
    dtype: torch.dtype,
    device: str,
    trust_remote_code: bool,
    transformers_src: str | None,
):
    loader = model_spec["loader"]
    model_path = model_spec["path"]

    if loader == "hf":
        return load_tokenizer_and_model(
            model_path=model_path,
            dtype=dtype,
            device=device,
            trust_remote_code=trust_remote_code,
            transformers_src=transformers_src,
        )

    enable_transformers_source(transformers_src)
    from gptqmodel import GPTQModel
    from transformers import AutoTokenizer

    tokenizer = prepare_tokenizer(AutoTokenizer.from_pretrained(model_path, trust_remote_code=trust_remote_code))
    wrapper = GPTQModel.load(
        model_path,
        device_map=build_device_map(device),
        device=device,
        trust_remote_code=trust_remote_code,
    )
    model = wrapper.model if hasattr(wrapper, "model") else wrapper
    model.eval()
    return tokenizer, model


def evaluate_task(
    model,
    tokenizer,
    task_name: str,
    examples: list[dict[str, Any]],
    max_new_tokens: int,
) -> dict[str, Any]:
    start_time = time.perf_counter()
    predictions: list[dict[str, Any]] = []
    num_correct = 0

    for example_index, example in enumerate(examples):
        if example["kind"] == "multiple_choice":
            scores = score_candidates(model, tokenizer, example["prompt"], example["labels"])
            prediction = max(scores.items(), key=lambda item: item[1])[0]
            correct = prediction == example["answer"]
            predictions.append(
                {
                    "index": example_index,
                    "prediction": prediction,
                    "answer": example["answer"],
                    "correct": bool(correct),
                    "scores": scores,
                }
            )
        else:
            generation = generate_text(model, tokenizer, example["prompt"], max_new_tokens=max_new_tokens)
            predicted_answer = extract_last_number(generation)
            correct = predicted_answer == example["answer"]
            predictions.append(
                {
                    "index": example_index,
                    "prediction": predicted_answer,
                    "answer": example["answer"],
                    "correct": bool(correct),
                    "generation": generation,
                }
            )

        num_correct += int(correct)
        if (example_index + 1) % 25 == 0:
            print(f"{task_name}: processed {example_index + 1}/{len(examples)}", flush=True)

    accuracy = float(num_correct / max(len(examples), 1))
    return {
        "primary_metric": "accuracy",
        "primary_score": accuracy,
        "num_examples": len(examples),
        "num_correct": num_correct,
        "elapsed_seconds": float(time.perf_counter() - start_time),
        "predictions": predictions,
    }


def main() -> None:
    args = parse_args()
    out_file = Path(args.out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    manifest, task_examples = load_suite(args.suite_dir)
    task_order = [task["name"] for task in manifest["tasks"]]
    model_specs = parse_model_specs(args.model_spec)
    dtype = getattr(torch, args.dtype)

    results: dict[str, Any] = {
        "suite_name": manifest["suite_name"],
        "suite_dir": str(Path(args.suite_dir).resolve()),
        "tasks": task_order,
        "models": model_specs,
        "results": {},
    }

    for model_spec in model_specs:
        print(f"evaluating {model_spec['name']} ({model_spec['loader']}) -> {model_spec['path']}", flush=True)
        tokenizer, model = load_model_for_eval(
            model_spec=model_spec,
            dtype=dtype,
            device=args.device,
            trust_remote_code=args.trust_remote_code,
            transformers_src=args.transformers_src,
        )
        try:
            task_metrics: dict[str, Any] = {}
            for task_name in task_order:
                task_metrics[task_name] = evaluate_task(
                    model=model,
                    tokenizer=tokenizer,
                    task_name=task_name,
                    examples=task_examples[task_name],
                    max_new_tokens=args.max_new_tokens,
                )
            overall_mean = float(
                sum(task_metrics[task_name]["primary_score"] for task_name in task_order) / max(len(task_order), 1)
            )
            results["results"][model_spec["name"]] = {
                "loader": model_spec["loader"],
                "model_path": model_spec["path"],
                "overall_mean": overall_mean,
                "task_metrics": task_metrics,
            }
        finally:
            del model
            del tokenizer
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    out_file.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()