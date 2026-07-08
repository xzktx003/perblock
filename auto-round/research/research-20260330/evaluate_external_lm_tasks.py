#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from auto_round.eval.evaluation import simple_evaluate_user_model


os.environ.setdefault("HF_HUB_DISABLE_XET", "1")


TASK_SPECS = {
    "arc_easy": {"dataset": "allenai/ai2_arc", "subset": "ARC-Easy", "split": "validation", "kind": "arc"},
    "arc_challenge": {"dataset": "allenai/ai2_arc", "subset": "ARC-Challenge", "split": "validation", "kind": "arc"},
    "pubmedqa": {"dataset": "bigbio/pubmed_qa", "subset": "pubmed_qa_labeled_fold0_source", "split": "test", "kind": "pubmedqa"},
    "medqa": {"dataset": "GBaker/MedQA-USMLE-4-options-hf", "subset": "default", "split": "test", "kind": "medqa"},
    "ceval_computer_network": {"dataset": "ceval/ceval-exam", "subset": "computer_network", "split": "val", "kind": "ceval"},
    "ceval_college_physics": {"dataset": "ceval/ceval-exam", "subset": "college_physics", "split": "val", "kind": "ceval"},
    "cmmlu_astronomy": {"dataset": "haonan-li/cmmlu", "subset": "astronomy", "split": "test", "kind": "cmmlu"},
    "cmmlu_machine_learning": {"dataset": "haonan-li/cmmlu", "subset": "machine_learning", "split": "test", "kind": "cmmlu"},
    "humaneval": {"dataset": "openai/openai_humaneval", "subset": "default", "split": "test", "kind": "humaneval"},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate FP and quantized models on mixed MCQ and HumanEval tasks.")
    parser.add_argument("--fp-model", default=None, help="Floating-point base model path.")
    parser.add_argument("--quant-model", action="append", default=[], help="Quant model spec in the form name=path.")
    parser.add_argument(
        "--reuse-fp-results-file",
        default=None,
        help="Optional existing json result file whose fp section will be reused instead of re-evaluating the floating-point model.",
    )
    parser.add_argument("--tasks", required=True, help="Comma-separated task names.")
    parser.add_argument("--out-file", required=True, help="Output json path.")
    parser.add_argument("--limit", type=float, default=None, help="Optional max examples per task.")
    parser.add_argument("--dtype", default="bfloat16", choices=["float16", "bfloat16", "float32"], help="Model loading dtype.")
    parser.add_argument("--device", default="cuda:0", help="Execution device.")
    parser.add_argument(
        "--humaneval-batch-size",
        type=int,
        default=4,
        help="Batch size used only for HumanEval generation.",
    )
    parser.add_argument(
        "--humaneval-max-batch-size",
        type=int,
        default=16,
        help="Maximum auto batch size passed to the HumanEval evaluator.",
    )
    parser.add_argument(
        "--allow-unsafe-code-eval",
        action="store_true",
        help="Required when running unsafe code-generation tasks such as HumanEval.",
    )
    parser.add_argument("--trust-remote-code", action="store_true", help="Enable trust_remote_code.")
    return parser.parse_args()


def parse_name_map(specs: list[str]) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for spec in specs:
        if "=" not in spec:
            raise ValueError(f"Invalid spec: {spec}")
        name, value = spec.split("=", 1)
        parsed[name.strip()] = value.strip()
    return parsed


def load_model(model_path: str, device: torch.device, dtype: torch.dtype, trust_remote_code: bool):
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=trust_remote_code)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=dtype,
            trust_remote_code=trust_remote_code,
        )
    except Exception:
        from transformers import AutoRoundConfig

        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            quantization_config=AutoRoundConfig(),
            dtype=dtype,
            trust_remote_code=trust_remote_code,
        )
    model.to(device)
    model.eval()
    return model, tokenizer


def build_example(task_name: str, row: dict[str, Any]) -> dict[str, Any]:
    kind = TASK_SPECS[task_name]["kind"]
    if kind == "arc":
        labels = row["choices"]["label"]
        texts = row["choices"]["text"]
        options = list(zip(labels, texts))
        prompt = row["question"] + "\n" + "\n".join(f"{label}. {text}" for label, text in options) + "\nAnswer:"
        return {"prompt": prompt, "labels": [label for label, _ in options], "answer": row["answerKey"]}
    if kind == "pubmedqa":
        options = [("A", "yes"), ("B", "no"), ("C", "maybe")]
        context = "\n".join(row["CONTEXTS"])
        prompt = f"Question: {row['QUESTION']}\nContext:\n{context}\n" + "\n".join(f"{label}. {text}" for label, text in options) + "\nAnswer:"
        answer_map = {"yes": "A", "no": "B", "maybe": "C"}
        return {"prompt": prompt, "labels": [label for label, _ in options], "answer": answer_map[row["final_decision"].strip().lower()]}
    if kind == "medqa":
        options = [("A", row["ending0"]), ("B", row["ending1"]), ("C", row["ending2"]), ("D", row["ending3"])]
        question = row["sent1"] if not row["sent2"] else f"{row['sent1']}\n{row['sent2']}"
        prompt = question + "\n" + "\n".join(f"{label}. {text}" for label, text in options) + "\nAnswer:"
        return {"prompt": prompt, "labels": [label for label, _ in options], "answer": ["A", "B", "C", "D"][int(row["label"])]}
    if kind == "ceval":
        options = [("A", row["A"]), ("B", row["B"]), ("C", row["C"]), ("D", row["D"])]
        prompt = row["question"] + "\n" + "\n".join(f"{label}. {text}" for label, text in options) + "\nAnswer:"
        return {"prompt": prompt, "labels": [label for label, _ in options], "answer": row["answer"]}
    if kind == "cmmlu":
        options = [("A", row["A"]), ("B", row["B"]), ("C", row["C"]), ("D", row["D"])]
        prompt = row["Question"] + "\n" + "\n".join(f"{label}. {text}" for label, text in options) + "\nAnswer:"
        return {"prompt": prompt, "labels": [label for label, _ in options], "answer": row["Answer"]}
    raise ValueError(f"Unsupported task kind: {kind}")


def load_task_examples(task_name: str, limit: float | None, trust_remote_code: bool) -> list[dict[str, Any]]:
    spec = TASK_SPECS[task_name]
    if spec["kind"] == "humaneval":
        return []
    dataset = load_dataset(
        spec["dataset"],
        spec["subset"],
        split=spec["split"],
        trust_remote_code=trust_remote_code,
    )
    if limit is not None:
        dataset = dataset.select(range(min(int(limit), len(dataset))))
    return [build_example(task_name, row) for row in dataset]


def finalize_results(results: dict[str, Any], tasks: list[str]) -> dict[str, Any]:
    fp_scores = {
        task_name: results["results"]["fp"]["task_metrics"][task_name]["primary_score"]
        for task_name in tasks
    }
    for model_name, payload in results["results"].items():
        model_scores = payload["task_metrics"]
        deltas = []
        relative_deltas = []
        task_runtimes = []
        for task_name in tasks:
            score = float(model_scores[task_name]["primary_score"])
            fp_score = float(fp_scores[task_name])
            gap = score - fp_score
            relative_gap = gap / max(abs(fp_score), 1e-12)
            model_scores[task_name]["gap_vs_fp"] = gap
            model_scores[task_name]["relative_gap_vs_fp"] = relative_gap
            deltas.append(gap)
            relative_deltas.append(relative_gap)
            task_runtimes.append(float(model_scores[task_name]["elapsed_seconds"]))
        payload["mean_primary_score"] = float(sum(model_scores[task]["primary_score"] for task in tasks) / len(tasks))
        payload["mean_gap_vs_fp"] = float(sum(deltas) / len(deltas))
        payload["mean_relative_gap_vs_fp"] = float(sum(relative_deltas) / len(relative_deltas))
        payload["mean_task_elapsed_seconds"] = float(sum(task_runtimes) / len(task_runtimes))
        payload["max_task_elapsed_seconds"] = float(max(task_runtimes))
    return results


def jsonable_value(value: Any) -> Any:
    if isinstance(value, (str, bool)) or value is None:
        return value
    if isinstance(value, (int, float)):
        return float(value)
    if hasattr(value, "item"):
        return jsonable_value(value.item())
    if isinstance(value, dict):
        return {str(key): jsonable_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable_value(item) for item in value]
    return str(value)


def humaneval_primary_metric(task_result: dict[str, Any]) -> str:
    preferred_keys = [
        "pass@1,create_test",
        "pass@1",
    ]
    for key in preferred_keys:
        if key in task_result:
            return key
    for key in task_result:
        if str(key).startswith("pass@1"):
            return str(key)
    return sorted(task_result.keys())[0]


@torch.inference_mode()
def evaluate_humaneval_task(
    model,
    tokenizer,
    task_name: str,
    limit: float | None,
    batch_size: int,
    max_batch_size: int,
) -> dict[str, Any]:
    os.environ["HF_ALLOW_CODE_EVAL"] = "1"
    task_start = time.perf_counter()
    result = simple_evaluate_user_model(
        model,
        tokenizer,
        tasks=[task_name],
        batch_size=batch_size,
        limit=limit,
        max_batch_size=max_batch_size,
        log_samples=False,
        confirm_run_unsafe_code=True,
    )
    task_result = result["results"][task_name]
    primary_metric = humaneval_primary_metric(task_result)

    n_samples = result.get("n-samples", {}).get(task_name, {})
    if isinstance(n_samples, dict):
        num_examples = int(n_samples.get("effective") or n_samples.get("original") or 0)
    elif isinstance(n_samples, (int, float)):
        num_examples = int(n_samples)
    else:
        num_examples = 0

    return {
        "primary_metric": primary_metric,
        "primary_score": float(task_result[primary_metric]),
        "num_examples": num_examples,
        "elapsed_seconds": float(time.perf_counter() - task_start),
        "raw": jsonable_value(task_result),
    }


@torch.inference_mode()
def score_candidates(model, tokenizer, prompt: str, labels: list[str], device: torch.device) -> dict[str, float]:
    candidates = [f" {label}" for label in labels]
    prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
    encodings = tokenizer([prompt + candidate for candidate in candidates], add_special_tokens=False, return_tensors="pt", padding=True)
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
        choice_slice = token_log_probs[row_index, choice_token_start:choice_token_end]
        scores[label] = float(choice_slice.mean().item())
    return scores


def evaluate_one_model(
    model_path: str,
    task_examples: dict[str, list[dict[str, Any]]],
    device: torch.device,
    dtype: torch.dtype,
    trust_remote_code: bool,
    limit: float | None,
    humaneval_batch_size: int,
    humaneval_max_batch_size: int,
) -> dict[str, Any]:
    model, tokenizer = load_model(model_path, device, dtype, trust_remote_code)
    model_start = time.perf_counter()
    try:
        task_metrics: dict[str, Any] = {}
        for task_name, examples in task_examples.items():
            kind = TASK_SPECS[task_name]["kind"]
            if kind == "humaneval":
                task_metrics[task_name] = evaluate_humaneval_task(
                    model=model,
                    tokenizer=tokenizer,
                    task_name=task_name,
                    limit=limit,
                    batch_size=humaneval_batch_size,
                    max_batch_size=humaneval_max_batch_size,
                )
                continue

            task_start = time.perf_counter()
            predictions: list[dict[str, Any]] = []
            num_correct = 0
            for example_index, example in enumerate(examples):
                scores = score_candidates(model, tokenizer, example["prompt"], example["labels"], device)
                prediction = max(scores.items(), key=lambda item: item[1])[0]
                correct = prediction == example["answer"]
                num_correct += int(correct)
                predictions.append({"index": example_index, "prediction": prediction, "answer": example["answer"], "correct": correct, "scores": scores})
            accuracy = num_correct / max(len(examples), 1)
            task_metrics[task_name] = {
                "primary_metric": "accuracy",
                "primary_score": float(accuracy),
                "num_examples": len(examples),
                "num_correct": int(num_correct),
                "elapsed_seconds": float(time.perf_counter() - task_start),
                "raw": {"accuracy": float(accuracy), "num_examples": len(examples)},
                "predictions": predictions,
            }
    finally:
        del model
        del tokenizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return {
        "task_metrics": task_metrics,
        "elapsed_seconds": float(time.perf_counter() - model_start),
        "raw": {task_name: payload["raw"] for task_name, payload in task_metrics.items()},
    }


def main() -> None:
    args = parse_args()
    out_file = Path(args.out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    if args.fp_model is None and args.reuse_fp_results_file is None:
        raise ValueError("Either --fp-model or --reuse-fp-results-file must be provided.")

    tasks = [item.strip() for item in args.tasks.split(",") if item.strip()]
    unknown_tasks = [task for task in tasks if task not in TASK_SPECS]
    if unknown_tasks:
        raise ValueError(f"Unknown tasks: {unknown_tasks}")
    if any(TASK_SPECS[task]["kind"] == "humaneval" for task in tasks) and not args.allow_unsafe_code_eval:
        raise ValueError("HumanEval requires --allow-unsafe-code-eval.")
    dtype = getattr(torch, args.dtype)
    device = torch.device(args.device)
    quant_models = parse_name_map(args.quant_model)
    task_examples = {
        task_name: load_task_examples(task_name, args.limit, args.trust_remote_code)
        for task_name in tasks
    }

    reused_fp_payload = None
    fp_model_path = args.fp_model
    if args.reuse_fp_results_file is not None:
        reuse_path = Path(args.reuse_fp_results_file)
        reused_results = json.loads(reuse_path.read_text(encoding="utf-8"))
        reused_tasks = reused_results.get("tasks", [])
        if reused_tasks != tasks:
            raise ValueError(f"Tasks in {reuse_path} do not match current tasks: {reused_tasks} vs {tasks}")
        reused_fp_payload = reused_results.get("results", {}).get("fp")
        if reused_fp_payload is None:
            raise ValueError(f"No fp section found in {reuse_path}")
        if fp_model_path is None:
            fp_model_path = reused_results.get("fp_model")

    model_specs = dict(quant_models)
    if reused_fp_payload is None:
        model_specs = {"fp": fp_model_path, **quant_models}

    results: dict[str, Any] = {
        "fp_model": fp_model_path,
        "quant_models": quant_models,
        "tasks": tasks,
        "limit": args.limit,
        "results": {},
    }

    if reused_fp_payload is not None:
        results["results"]["fp"] = reused_fp_payload
        out_file.write_text(json.dumps(finalize_results(results, tasks), indent=2, ensure_ascii=False), encoding="utf-8")

    for model_name, model_path in model_specs.items():
        print(f"evaluating {model_name} -> {model_path}", flush=True)
        results["results"][model_name] = evaluate_one_model(
            model_path,
            task_examples,
            device,
            dtype,
            args.trust_remote_code,
            args.limit,
            args.humaneval_batch_size,
            args.humaneval_max_batch_size,
        )
        if "fp" in results["results"]:
            out_file.write_text(json.dumps(finalize_results(results, tasks), indent=2, ensure_ascii=False), encoding="utf-8")

    if "fp" not in results["results"]:
        raise ValueError("FP results are unavailable; cannot compute gaps versus fp.")
    out_file.write_text(json.dumps(finalize_results(results, tasks), indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()