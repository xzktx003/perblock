#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path
from typing import Any

from datasets import load_dataset
import requests


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the local expanded benchmark suite for research-20260403.")
    parser.add_argument(
        "--config-file",
        default="research/research-20260403/configs/benchmark_tasks.json",
        help="Task configuration JSON.",
    )
    parser.add_argument(
        "--out-dir",
        default="research/research-20260403/data/benchmark_suite",
        help="Output directory for normalized benchmark JSONL files.",
    )
    parser.add_argument("--seed", type=int, default=None, help="Override the sampling seed defined in the config file.")
    parser.add_argument(
        "--task-names",
        default=None,
        help="Optional comma-separated subset of task names to build.",
    )
    return parser.parse_args()


def load_config(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def fetch_rows_dataset(task: dict[str, Any], max_page_size: int = 100):
    target_size = max(int(task.get("target_size", 200)), 1)
    dataset_name = task["dataset"]
    config_name = task.get("subset") or "default"
    split_name = task["split"]
    rows: list[dict[str, Any]] = []
    offset = 0
    while len(rows) < target_size:
        remaining = target_size - len(rows)
        params = {
            "dataset": dataset_name,
            "config": config_name,
            "split": split_name,
            "offset": offset,
            "length": min(max_page_size, remaining),
        }
        response = None
        last_error: Exception | None = None
        for attempt in range(5):
            try:
                response = requests.get(
                    "https://datasets-server.huggingface.co/rows",
                    params=params,
                    timeout=30,
                )
                response.raise_for_status()
                last_error = None
                break
            except requests.RequestException as exc:
                last_error = exc
                if attempt == 4:
                    raise
                wait_seconds = 2 ** attempt
                print(
                    f"retrying rows fetch for {dataset_name}/{split_name} offset={offset} after {exc}",
                    flush=True,
                )
                time.sleep(wait_seconds)
        if response is None:
            raise RuntimeError(f"Failed to fetch rows for {dataset_name}/{split_name}: {last_error}")
        payload_rows = [payload["row"] for payload in response.json().get("rows", [])]
        if not payload_rows:
            break
        rows.extend(payload_rows)
        offset += len(payload_rows)
    return rows


def load_source_dataset(task: dict[str, Any]):
    if task["name"] in {"gpqa_diamond_0_shot", "gsm8k", "boolq", "hellaswag", "medmcqa"}:
        return fetch_rows_dataset(task)

    kwargs: dict[str, Any] = {
        "split": task["split"],
        "trust_remote_code": bool(task.get("trust_remote_code", False)),
    }
    subset = task.get("subset")
    if subset:
        return load_dataset(task["dataset"], subset, **kwargs)
    return load_dataset(task["dataset"], **kwargs)


def extract_choice_label(text: str) -> str:
    match = re.search(r"boxed\{([A-E])\}", text, flags=re.IGNORECASE)
    if match is None:
        raise RuntimeError(f"Unable to extract boxed answer from: {text[:200]}")
    return match.group(1).upper()


def extract_gsm8k_answer(text: str) -> str:
    if "####" in text:
        text = text.split("####")[-1]
    matches = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    if not matches:
        raise RuntimeError(f"Unable to extract numeric answer from: {text[:200]}")
    return matches[-1].replace(",", "")


def parse_mathqa_labels(options_text: str) -> list[str]:
    labels = re.findall(r"([a-eA-E])\s*[\)\.:]", options_text)
    if labels:
        ordered: list[str] = []
        for label in labels:
            label = label.upper()
            if label not in ordered:
                ordered.append(label)
        return ordered
    return ["A", "B", "C", "D", "E"]


def indexed_labels(count: int) -> list[str]:
    return [chr(ord("A") + index) for index in range(count)]


def normalize_record(task: dict[str, Any], row: dict[str, Any], source_index: int) -> dict[str, Any]:
    task_name = task["name"]
    if task_name == "arc_challenge":
        options = list(zip(row["choices"]["label"], row["choices"]["text"]))
        prompt = row["question"] + "\n" + "\n".join(f"{label}. {text}" for label, text in options) + "\nAnswer:"
        return {
            "task": task_name,
            "kind": "multiple_choice",
            "prompt": prompt,
            "labels": [label for label, _ in options],
            "answer": row["answerKey"],
            "source_index": source_index,
            "metadata": {"id": row.get("id")},
        }
    if task_name == "gpqa_diamond_0_shot":
        prompt = str(row["problem"]).strip() + "\nAnswer:"
        return {
            "task": task_name,
            "kind": "multiple_choice",
            "prompt": prompt,
            "labels": ["A", "B", "C", "D"],
            "answer": extract_choice_label(str(row["solution"])),
            "source_index": source_index,
            "metadata": {"domain": row.get("domain")},
        }
    if task_name == "mathqa":
        labels = parse_mathqa_labels(str(row["options"]))
        prompt = f"{row['Problem']}\n{row['options']}\nAnswer:"
        return {
            "task": task_name,
            "kind": "multiple_choice",
            "prompt": prompt,
            "labels": labels,
            "answer": str(row["correct"]).strip().upper(),
            "source_index": source_index,
            "metadata": {"category": row.get("category")},
        }
    if task_name == "mmlu":
        labels = indexed_labels(len(row["choices"]))
        prompt = f"Question: {row['question']}\n" + "\n".join(
            f"{label}. {text}" for label, text in zip(labels, row["choices"])
        ) + "\nAnswer:"
        return {
            "task": task_name,
            "kind": "multiple_choice",
            "prompt": prompt,
            "labels": labels,
            "answer": labels[int(row["answer"])],
            "source_index": source_index,
            "metadata": {"subject": row.get("subject")},
        }
    if task_name == "gsm8k":
        prompt = (
            "Solve the following math word problem. Show concise reasoning and end with a final line in the form "
            "'Answer: <number>'.\n"
            f"Question: {row['question']}\nAnswer:"
        )
        return {
            "task": task_name,
            "kind": "generative",
            "prompt": prompt,
            "answer": extract_gsm8k_answer(str(row["answer"])),
            "source_index": source_index,
            "metadata": {},
        }
    if task_name == "boolq":
        prompt = (
            f"Passage: {row['passage']}\n"
            f"Question: {row['question']}\n"
            "A. yes\nB. no\nAnswer:"
        )
        return {
            "task": task_name,
            "kind": "multiple_choice",
            "prompt": prompt,
            "labels": ["A", "B"],
            "answer": "A" if bool(row["answer"]) else "B",
            "source_index": source_index,
            "metadata": {},
        }
    if task_name == "hellaswag":
        labels = ["A", "B", "C", "D"]
        endings = list(row["endings"])
        prompt = f"Context: {row['ctx'].strip()}\n" + "\n".join(
            f"{label}. {text}" for label, text in zip(labels, endings)
        ) + "\nAnswer:"
        return {
            "task": task_name,
            "kind": "multiple_choice",
            "prompt": prompt,
            "labels": labels,
            "answer": labels[int(row["label"])],
            "source_index": source_index,
            "metadata": {"activity_label": row.get("activity_label")},
        }
    if task_name == "medmcqa":
        labels = ["A", "B", "C", "D"]
        options = [row["opa"], row["opb"], row["opc"], row["opd"]]
        prompt = f"Question: {row['question']}\n" + "\n".join(
            f"{label}. {text}" for label, text in zip(labels, options)
        ) + "\nAnswer:"
        return {
            "task": task_name,
            "kind": "multiple_choice",
            "prompt": prompt,
            "labels": labels,
            "answer": labels[int(row["cop"])],
            "source_index": source_index,
            "metadata": {"subject_name": row.get("subject_name")},
        }
    if task_name == "piqa":
        prompt = f"Goal: {row['goal']}\nA. {row['sol1']}\nB. {row['sol2']}\nAnswer:"
        return {
            "task": task_name,
            "kind": "multiple_choice",
            "prompt": prompt,
            "labels": ["A", "B"],
            "answer": "A" if int(row["label"]) == 0 else "B",
            "source_index": source_index,
            "metadata": {},
        }
    if task_name == "pubmedqa":
        context = "\n".join(row["CONTEXTS"])
        prompt = (
            f"Question: {row['QUESTION']}\n"
            f"Context:\n{context}\n"
            "A. yes\nB. no\nC. maybe\nAnswer:"
        )
        answer = {"yes": "A", "no": "B", "maybe": "C"}[str(row["final_decision"]).strip().lower()]
        return {
            "task": task_name,
            "kind": "multiple_choice",
            "prompt": prompt,
            "labels": ["A", "B", "C"],
            "answer": answer,
            "source_index": source_index,
            "metadata": {},
        }
    raise ValueError(f"Unsupported task: {task_name}")


def main() -> None:
    args = parse_args()
    config = load_config(args.config_file)
    seed = int(args.seed if args.seed is not None else config.get("seed", 20260403))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    requested_tasks = None
    if args.task_names:
        requested_tasks = {name.strip() for name in args.task_names.split(",") if name.strip()}

    manifest: dict[str, Any] = {
        "suite_name": config["suite_name"],
        "seed": seed,
        "task_files": {},
        "tasks": [],
    }

    for task_index, task in enumerate(config["tasks"]):
        if requested_tasks is not None and task["name"] not in requested_tasks:
            continue
        dataset = load_source_dataset(task)
        target_size = int(task.get("target_size", -1))
        if target_size > 0 and len(dataset) > target_size:
            if hasattr(dataset, "shuffle") and hasattr(dataset, "select"):
                dataset = dataset.shuffle(seed=seed + task_index).select(range(target_size))
            else:
                indices = list(range(len(dataset)))
                random.Random(seed + task_index).shuffle(indices)
                dataset = [dataset[index] for index in indices[:target_size]]

        normalized = [normalize_record(task, row, source_index=index) for index, row in enumerate(dataset)]
        out_file = out_dir / f"{task['name']}.jsonl"
        with out_file.open("w", encoding="utf-8") as handle:
            for row in normalized:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

        manifest["task_files"][task["name"]] = str(out_file)
        manifest["tasks"].append(
            {
                "name": task["name"],
                "display_name": task.get("display_name", task["name"]),
                "role": task["role"],
                "group": task["group"],
                "kind": task["kind"],
                "target_size": target_size,
                "actual_size": len(normalized),
                "dataset": task["dataset"],
                "subset": task.get("subset"),
                "split": task["split"],
                "source_note": task.get("source_note"),
            }
        )
        print(f"built {task['name']} -> {len(normalized)} examples", flush=True)

    (out_dir / "suite_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()