#!/usr/bin/env python3
"""Evaluate IFEval with lm-eval's official task and the locally cached Arrow data."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.util
from importlib import metadata
import json
import math
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pyarrow as pa
import pyarrow.ipc as ipc
import torch


PROJECT_ROOT = Path("/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock")
LM_EVAL_VERSION = "0.4.4"
LM_EVAL_WHEEL = (
    PROJECT_ROOT
    / "code/research_propagation/vendor/lm_eval_0_4_4/wheel/lm_eval-0.4.4-py3-none-any.whl"
)
LM_EVAL_SITE = PROJECT_ROOT / "code/research_propagation/vendor/lm_eval_0_4_4/site"
IFEVAL_ARROW = Path(
    "/data01/home/zukang.xu/.cache/huggingface/datasets/google___if_eval/default/0.0.0/"
    "966cd89545d6b6acfd7638bc708b98261ca58e84/if_eval-train.arrow"
)
IFEVAL_PROTOCOL_VERSION = "ifeval_explicit_chat_template_v2"
IFEVAL_CACHE_ROOT = PROJECT_ROOT / "code/research_propagation/results/ifeval_request_cache"


def _activate_pinned_lm_eval() -> str:
    if not LM_EVAL_WHEEL.is_file():
        raise FileNotFoundError(f"pinned lm-eval wheel is missing: {LM_EVAL_WHEEL}")

    LM_EVAL_SITE.mkdir(parents=True, exist_ok=True)
    lock_path = LM_EVAL_SITE.parent / "install.lock"
    with lock_path.open("w", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        package_init = LM_EVAL_SITE / "lm_eval/__init__.py"
        if not package_init.is_file():
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "install",
                    "--no-index",
                    "--no-deps",
                    "--disable-pip-version-check",
                    "--target",
                    str(LM_EVAL_SITE),
                    str(LM_EVAL_WHEEL),
                ],
                check=True,
            )

    site = str(LM_EVAL_SITE)
    if site in sys.path:
        sys.path.remove(site)
    sys.path.insert(0, site)

    import lm_eval

    installed_version = metadata.version("lm-eval")
    module_path = Path(lm_eval.__file__).resolve()
    if installed_version != LM_EVAL_VERSION or not module_path.is_relative_to(LM_EVAL_SITE.resolve()):
        raise RuntimeError(
            "IFEval must use the document-pinned lm-eval version "
            f"{LM_EVAL_VERSION}; loaded {installed_version} from {module_path}"
        )
    return installed_version


def _ensure_immutabledict() -> str:
    try:
        import immutabledict  # noqa: F401

        return "environment"
    except ModuleNotFoundError:
        version = f"python{sys.version_info.major}.{sys.version_info.minor}"
        package = (
            Path(sys.prefix).parent
            / "gptqmodel"
            / "lib"
            / version
            / "site-packages"
            / "immutabledict"
            / "__init__.py"
        )
        if not package.is_file():
            raise RuntimeError(
                "lm-eval's IFEval task imports immutabledict, which is absent in this environment; "
                "a compatible package must already exist in a sibling environment"
            )
        spec = importlib.util.spec_from_file_location("immutabledict", package)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"cannot load existing immutabledict module: {package}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return str(package)


def _install_cached_dataset_loader() -> dict[str, object]:
    if not IFEVAL_ARROW.is_file():
        raise FileNotFoundError(IFEVAL_ARROW)

    import datasets
    from datasets import Dataset, DatasetDict, DatasetInfo, Features
    from datasets.table import InMemoryTable

    arrow_source = pa.memory_map(str(IFEVAL_ARROW), "r")
    table = ipc.open_stream(arrow_source).read_all()
    # The cached Arrow metadata uses the legacy `_type: List` marker. Current
    # datasets releases removed that feature name; the physical Arrow schema
    # itself is valid, so rebuild the same rows from that schema without the
    # stale Hugging Face metadata rather than rewriting the shared cache.
    table = table.replace_schema_metadata(None)
    features = Features.from_arrow_schema(table.schema)
    local_dataset = Dataset(
        InMemoryTable(table),
        info=DatasetInfo(features=features),
    )
    local_dataset_dict = DatasetDict({"train": local_dataset})
    original_loader = datasets.load_dataset

    def load_dataset(path, *args, **kwargs):
        if str(path) == "google/IFEval":
            split = kwargs.get("split")
            return local_dataset_dict[split] if split else local_dataset_dict
        return original_loader(path, *args, **kwargs)

    datasets.load_dataset = load_dataset
    return {
        "dataset_path": "google/IFEval",
        "cached_arrow": str(IFEVAL_ARROW),
        "rows": len(local_dataset),
        "features_sha256": hashlib.sha256(
            json.dumps(features.to_dict(), sort_keys=True, default=str).encode("utf-8")
        ).hexdigest(),
        "compatibility": "read Arrow schema directly; do not modify the shared dataset cache",
        "_arrow_source": arrow_source,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--model-key", required=True)
    parser.add_argument("--condition", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--device-map", default=None, help="Transformers device map, e.g. auto for multi-GPU evaluation")
    parser.add_argument("--max-memory-per-gpu", default=None, help="Per-GPU Transformers placement limit, e.g. 20GiB")
    parser.add_argument(
        "--require-cuda-only-device-map",
        action="store_true",
        help="Fail if Transformers places any model module on CPU or disk.",
    )
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    return parser.parse_args()


def _resolved_device_map(model) -> tuple[dict[str, str], list[str], bool]:
    raw = getattr(model, "hf_device_map", None)
    if not isinstance(raw, dict):
        return {}, [], False

    def label(device: object) -> str:
        if isinstance(device, int):
            return f"cuda:{device}"
        if isinstance(device, torch.device):
            return f"{device.type}:{device.index}" if device.index is not None else device.type
        value = str(device)
        if value.isdigit():
            return f"cuda:{value}"
        if value.startswith("cuda:"):
            return value
        return value.lower()

    normalized = {str(module): label(device) for module, device in raw.items()}
    devices = sorted(set(normalized.values()))
    cuda_only = bool(devices) and all(device.startswith("cuda:") for device in devices)
    return normalized, devices, cuda_only


def _checkpoint_fingerprint(model_path: Path) -> tuple[str, list[dict[str, object]]]:
    """Namespace resumable generations by the exact local checkpoint manifest."""
    known_metadata = {
        "config.json",
        "generation_config.json",
        "quantization_config.json",
        "model.safetensors.index.json",
        "pytorch_model.bin.index.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "added_tokens.json",
        "vocab.json",
        "merges.txt",
    }
    weight_suffixes = {".safetensors", ".bin", ".pt", ".pth", ".model", ".tiktoken"}
    files = [
        path
        for path in model_path.rglob("*")
        if path.is_file() and (path.name in known_metadata or path.suffix in weight_suffixes)
    ]
    weights = [path for path in files if path.suffix in weight_suffixes]
    if not weights:
        raise RuntimeError(f"checkpoint has no recognized weight files: {model_path}")
    manifest = []
    for path in sorted(files):
        stat = path.stat()
        manifest.append(
            {
                "path": path.relative_to(model_path).as_posix(),
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
            }
        )
    payload = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest(), manifest


def _thinking_setting(model_key: str) -> bool | None:
    if model_key.startswith("qwen3_8_27b_"):
        return True
    if model_key.startswith("qwen3_"):
        return False
    return None


def _install_chat_template_protocol(hflm, tokenizer, enable_thinking: bool | None) -> bool:
    """Apply the documented Qwen thinking flag to the tokenizer's real template."""
    if enable_thinking is None:
        return False

    def apply_chat_template(chat_history):
        return tokenizer.apply_chat_template(
            chat_history,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )

    hflm.apply_chat_template = apply_chat_template
    return True


def _strip_thinking_trace(response: object) -> str:
    text = str(response)
    closing_tag = "</think>"
    if closing_tag not in text:
        return ""
    return text.split(closing_tag, 1)[1].lstrip()


def _install_thinking_trace_filter(hflm, enable_thinking: bool) -> bool:
    if not enable_thinking:
        return False
    original_generate_until = hflm.generate_until

    def generate_until(requests):
        responses = original_generate_until(requests)
        return [_strip_thinking_trace(response) for response in responses]

    hflm.generate_until = generate_until
    return True


def main() -> None:
    args = _parse_args()
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    if args.max_memory_per_gpu and args.device_map is None:
        raise ValueError("--max-memory-per-gpu requires --device-map")
    if not args.preflight_only and not args.model.is_dir():
        raise FileNotFoundError(args.model)
    if not args.preflight_only and args.output.exists():
        raise FileExistsError(args.output)

    lm_eval_version = _activate_pinned_lm_eval()
    immutabledict_source = _ensure_immutabledict()
    dataset_info = _install_cached_dataset_loader()
    arrow_source = dataset_info.pop("_arrow_source")

    # Import after the local dataset loader and missing optional module are in
    # place, so lm-eval builds its own IFEval task without network access.
    from lm_eval.tasks import TaskManager

    loaded = TaskManager().load_task_or_group("ifeval")
    task = loaded["ifeval"]
    # simple_evaluate may normalize or mutate the TaskConfig during request
    # construction. Snapshot the official task defaults before evaluation so
    # the saved receipt and report record the generation protocol actually used.
    task_generation_kwargs = dict(task.config.get("generation_kwargs") or {})
    task_version = (task.config.get("metadata") or {}).get("version")
    if len(task.eval_docs) != int(dataset_info["rows"]):
        raise RuntimeError(
            f"IFEval task row count mismatch: task={len(task.eval_docs)} data={dataset_info['rows']}"
        )
    if args.preflight_only:
        print(
            json.dumps(
                {
                    "task": "ifeval",
                    "lm_eval_version": lm_eval_version,
                    "rows": len(task.eval_docs),
                    "metrics": [item["metric"] for item in task.config["metric_list"]],
                    "immutabledict_source": immutabledict_source,
                    "dataset": dataset_info,
                },
                ensure_ascii=False,
            )
        )
        return

    from lm_eval import simple_evaluate
    from lm_eval.models.huggingface import HFLM
    from research_propagation.qwen35_loader import load_transformers_model

    dtype = getattr(torch, args.dtype)
    max_memory = (
        {index: args.max_memory_per_gpu for index in range(torch.cuda.device_count())}
        | {"cpu": "128GiB"}
        if args.max_memory_per_gpu
        else None
    )
    tokenizer, model = load_transformers_model(
        str(args.model),
        dtype=dtype,
        device=torch.device(args.device),
        trust_remote_code=args.trust_remote_code,
        device_map=args.device_map,
        max_memory=max_memory,
    )
    resolved_device_map, placement_devices, cuda_only_device_map = _resolved_device_map(model)
    if args.require_cuda_only_device_map and not cuda_only_device_map:
        raise RuntimeError(
            "CUDA-only placement was required, but the resolved device map is "
            f"{placement_devices or 'missing'}"
        )
    # lm-eval's HFLM generation call explicitly uses KV caching. Keep the model
    # and generation configs aligned and record that setting in the receipt.
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = True
    generation_config = getattr(model, "generation_config", None)
    if generation_config is not None:
        generation_config.use_cache = True
    print(
        "IFEval generation cache enabled:",
        bool(getattr(generation_config, "use_cache", getattr(model.config, "use_cache", False))),
        flush=True,
    )
    chat_template = getattr(tokenizer, "chat_template", None)
    if not chat_template:
        raise RuntimeError("IFEval requires the model's official chat template, but none is available")
    chat_template_sha256 = hashlib.sha256(str(chat_template).encode("utf-8")).hexdigest()

    # lm-eval 0.4.4 accepts these controls as extra constructor kwargs but does
    # not forward them to the tokenizer template or remove reasoning traces.
    # Apply the document's per-model policy explicitly at those two boundaries.
    enable_thinking = _thinking_setting(args.model_key)
    think_trace_policy = (
        "remove_text_through_first_closing_think_tag"
        if enable_thinking is True
        else None
    )
    checkpoint_fingerprint, checkpoint_manifest = _checkpoint_fingerprint(args.model)
    cache_identity = {
        "protocol_version": IFEVAL_PROTOCOL_VERSION,
        "checkpoint_fingerprint": checkpoint_fingerprint,
        "chat_template_sha256": chat_template_sha256,
        "dataset_features_sha256": dataset_info["features_sha256"],
        "task_version": task_version,
        "dtype": args.dtype,
        "generation_kwargs": task_generation_kwargs,
        "enable_thinking": enable_thinking,
    }
    cache_namespace = hashlib.sha256(
        json.dumps(cache_identity, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    ).hexdigest()
    cache_dir = IFEVAL_CACHE_ROOT / (
        f"{args.model_key}_{checkpoint_fingerprint[:16]}_{cache_namespace[:16]}"
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_prefix = cache_dir / "responses"

    hflm = HFLM(
        pretrained=model,
        tokenizer=tokenizer,
        device=args.device,
        dtype=dtype,
        batch_size=args.batch_size,
        max_batch_size=args.batch_size,
    )
    chat_template_control_applied = _install_chat_template_protocol(
        hflm, tokenizer, enable_thinking
    )
    think_trace_filter_applied = _install_thinking_trace_filter(
        hflm, enable_thinking is True
    )
    started = time.perf_counter()
    result = simple_evaluate(
        model=hflm,
        tasks=["ifeval"],
        batch_size=args.batch_size,
        max_batch_size=args.batch_size,
        apply_chat_template=True,
        log_samples=True,
        use_cache=str(cache_prefix),
    )
    elapsed = time.perf_counter() - started

    metrics = result["results"]["ifeval"]
    required = (
        "prompt_level_strict_acc,none",
        "inst_level_strict_acc,none",
        "prompt_level_loose_acc,none",
        "inst_level_loose_acc,none",
    )
    values = {name: float(metrics[name]) for name in required}
    if not all(math.isfinite(value) for value in values.values()):
        raise RuntimeError("IFEval returned a non-finite score")
    n_samples = result.get("n-samples", {}).get("ifeval", {})
    if isinstance(n_samples, dict):
        n_samples = n_samples.get("effective", n_samples.get("original"))
    if int(n_samples or 0) != len(task.eval_docs):
        raise RuntimeError(f"IFEval incomplete: evaluated {n_samples} / {len(task.eval_docs)} prompts")

    payload = {
        "model": str(args.model.resolve()),
        "model_key": args.model_key,
        "condition": args.condition,
        "task": "ifeval",
        "task_version": task_version,
        "lm_eval_version": lm_eval_version,
        "num_prompts": int(n_samples),
        "table_metric": "prompt_level_strict_acc,none",
        "table_score": values["prompt_level_strict_acc,none"],
        "table_score_percent": 100.0 * values["prompt_level_strict_acc,none"],
        "metrics": values,
        "dataset": dataset_info,
        "generation": {
            "num_fewshot": 0,
            "max_gen_toks": task_generation_kwargs.get("max_gen_toks"),
            "do_sample": task_generation_kwargs.get("do_sample"),
            "temperature": task_generation_kwargs.get("temperature"),
            "batch_size": args.batch_size,
            "apply_chat_template": True,
            "chat_template_sha256": chat_template_sha256,
            "enable_thinking": enable_thinking,
            "think_end_token": "</think>" if enable_thinking is True else None,
            "chat_template_control_applied": chat_template_control_applied,
            "think_trace_filter_applied": think_trace_filter_applied,
            "think_trace_policy": think_trace_policy,
            "use_cache": True,
            "response_cache_prefix": str(cache_prefix),
        },
        "protocol_version": IFEVAL_PROTOCOL_VERSION,
        "checkpoint_fingerprint": checkpoint_fingerprint,
        "checkpoint_file_manifest": checkpoint_manifest,
        "response_cache_namespace": {**cache_identity, "sha256": cache_namespace},
        "dtype": args.dtype,
        "device": args.device,
        "device_map": args.device_map,
        "resolved_device_map": resolved_device_map,
        "placement_devices": placement_devices,
        "cuda_only_device_map": cuda_only_device_map,
        "max_memory_per_gpu": args.max_memory_per_gpu,
        "immutabledict_source": immutabledict_source,
        "elapsed_seconds": elapsed,
        "complete": True,
        "recorded_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    samples = result.get("samples", {}).get("ifeval", [])
    samples_path = args.output.with_name(f"{args.output.stem}_samples.jsonl")
    with samples_path.open("w", encoding="utf-8") as stream:
        for sample in samples:
            stream.write(json.dumps(sample, ensure_ascii=False, default=str) + "\n")

    stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S")
    report_path = PROJECT_ROOT / "report" / f"{args.model_key}_ifeval_{stamp}_实验报告.md"
    report = f'''# {args.condition} IFEval 评测报告

## 实验目的

补齐飞书主表中“{args.condition}”的 IFEval 指标。该项单独报告，不计入主要六任务或八任务平均分。

## 实验原理

IFEval 使用可验证的指令判断模型是否遵循用户要求。按 IFEval 任务实现计算 prompt-level 与 instruction-level 的 strict/loose accuracy。表格单值采用 prompt-level strict accuracy，即一个提示中的所有可验证指令均满足时，该提示才记为通过；其余三项同步保存在 JSON 结果中。

## 实验步骤

1. 从 Hugging Face 缓存中的官方 IFEval Arrow 数据读取全部提示，保持原始样本不变。
2. 用模型自带的 chat template 将每条提示封装为用户消息，调用 lm-evaluation-harness 的 `ifeval` 官方任务生成回答。
3. 使用任务自带验证器计算四项 IFEval accuracy，核对全量 541 个 prompt 均已评测。
4. 保存逐样本生成结果、指标 JSON 与带时间戳实验报告。

## 实验配置

| 项目 | 配置 |
|---|---|
| 模型条件 | {args.condition} |
| 模型 | `{args.model}` |
| 数据集 | Google IFEval，缓存 Arrow，{len(task.eval_docs)} prompts |
| 任务工具 | lm-evaluation-harness `ifeval`，版本 {payload['lm_eval_version']} |
| 指标 | prompt-level strict、instruction-level strict、prompt-level loose、instruction-level loose |
| 表格口径 | prompt-level strict accuracy |
| Prompt 格式 | checkpoint 自带官方 chat template（SHA-256: `{chat_template_sha256}`） |
| 生成配置 | 0-shot；max_gen_toks={payload['generation']['max_gen_toks']}；do_sample={payload['generation']['do_sample']}；temperature={payload['generation']['temperature']} |
| 推理配置 | enable_thinking={payload['generation']['enable_thinking']}；模板参数实际生效={payload['generation']['chat_template_control_applied']}；推理文本过滤={payload['generation']['think_trace_policy']} |
| 缓存配置 | lm-eval逐请求响应缓存：`{cache_prefix}`；协议版本={IFEVAL_PROTOCOL_VERSION} |
| 运行配置 | dtype={args.dtype}；batch size={args.batch_size}；device={args.device}；设备映射={placement_devices}；仅CUDA放置={cuda_only_device_map} |

## 实验结果

| 指标 | 结果 |
|---|---:|
| Prompt-level strict accuracy（表格值） | {payload['table_score_percent']:.4f}% |
| Instruction-level strict accuracy | {100.0 * values['inst_level_strict_acc,none']:.4f}% |
| Prompt-level loose accuracy | {100.0 * values['prompt_level_loose_acc,none']:.4f}% |
| Instruction-level loose accuracy | {100.0 * values['inst_level_loose_acc,none']:.4f}% |
| 完成 prompt 数 | {payload['num_prompts']} / {len(task.eval_docs)} |
| 耗时 | {elapsed:.1f} 秒 |

## 结果文件

- 指标：`{args.output}`
- 逐样本生成：`{samples_path}`
- 报告：`{report_path}`
'''
    report_path.write_text(report, encoding="utf-8")
    print(json.dumps({"output": str(args.output), "report": str(report_path),
                      "table_score_percent": payload["table_score_percent"],
                      "instruction_level_strict_percent": 100.0 * values["inst_level_strict_acc,none"]},
                     ensure_ascii=False))

    # Keep the Arrow mmap alive through task execution and output serialization.
    _ = arrow_source


if __name__ == "__main__":
    main()
