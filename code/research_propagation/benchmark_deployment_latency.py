#!/usr/bin/env python3
"""Benchmark deployment-time load and prefill latency for Qwen3-8B checkpoints.

The runner is intentionally narrow and reproducible:

* it benchmarks exactly one visible CUDA device by default;
* it evaluates checkpoints sequentially in a fixed order;
* it records model load time, prefill latency/token throughput, and CUDA peak
  memory into one JSON file;
* importing this module does not import torch, transformers, or touch CUDA.

Default checkpoints follow the repository's Qwen3-8B W3/G128 anchor and the
latest fixed budget-curve B1/B4 materializations. Override the paths when
running a different frozen candidate set.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import platform
import statistics
import time
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_ROOT = PROJECT_ROOT / "code" / "research_propagation" / "results"

DEFAULT_SOURCE = "/data01/datasets/Qwen3-8B"
DEFAULT_ANCHOR = (
    RESULTS_ROOT / "qwen3_8b_w3_autoround_full_128x2048_i200_20260825" / "model"
)
DEFAULT_B1 = (
    RESULTS_ROOT
    / "rcca_budget_curve_qwen3_8b_fixed_b1_20260928-1745"
    / "run"
    / "exact"
    / "afs_cba_interruptible"
    / "combined"
)
DEFAULT_B4 = (
    RESULTS_ROOT
    / "rcca_budget_curve_qwen3_8b_fixed_b4_20260928-1840"
    / "run"
    / "exact"
    / "afs_cba_interruptible"
    / "combined"
)


@dataclass(frozen=True)
class ModelSpec:
    label: str
    path: Path
    blocks: list[int]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-model", default=DEFAULT_SOURCE)
    parser.add_argument("--anchor-model", type=Path, default=DEFAULT_ANCHOR)
    parser.add_argument("--b1-model", type=Path, default=DEFAULT_B1)
    parser.add_argument("--b4-model", type=Path, default=DEFAULT_B4)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "JSON output path. Defaults to "
            "code/research_propagation/results/deployment_latency_qwen3_8b_<UTC>.json"
        ),
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--loader",
        choices=("transformers", "gptqmodel"),
        default="transformers",
        help=(
            "Use transformers for AutoRound/AutoGPTQ-style HF checkpoints. "
            "Use gptqmodel only for native GPTQModel deployment checkpoints."
        ),
    )
    parser.add_argument("--gptq-backend", default="torch")
    parser.add_argument("--dtype", choices=("float16", "bfloat16", "float32", "auto"), default="bfloat16")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--prefill-seqlen", type=int, default=2048)
    parser.add_argument("--warmup-iters", type=int, default=2)
    parser.add_argument("--measure-iters", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument(
        "--require-single-visible-gpu",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Require torch.cuda.device_count() == 1 before benchmarking.",
    )
    parser.add_argument(
        "--prompt-text",
        default=(
            "Deployment latency benchmark for a quantized Qwen3 checkpoint. "
            "This deterministic prompt is repeated to the requested prefill length. "
        ),
    )
    return parser.parse_args()


def _default_output_path() -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    return RESULTS_ROOT / f"deployment_latency_qwen3_8b_{stamp}.json"


def _dtype_from_name(torch: Any, name: str) -> Any:
    if name == "auto":
        return "auto"
    return {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[name]


def _require_checkpoint(path: Path, label: str) -> Path:
    resolved = path.expanduser().resolve()
    if not resolved.is_dir():
        raise FileNotFoundError(f"{label} checkpoint directory does not exist: {resolved}")
    config = resolved / "config.json"
    if not config.is_file():
        raise FileNotFoundError(f"{label} checkpoint is missing config.json: {config}")
    return resolved


def _load_json_if_present(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _cuda_device_index(device: str) -> int:
    if device == "cuda":
        return 0
    if device.startswith("cuda:"):
        return int(device.split(":", 1)[1])
    raise ValueError(f"deployment benchmark requires a CUDA device, got {device!r}")


def _make_input_ids(tokenizer: Any, torch: Any, *, text: str, seqlen: int, batch_size: int, device: str) -> Any:
    if seqlen <= 0:
        raise ValueError("--prefill-seqlen must be positive")
    if batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    token_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if not token_ids:
        fallback = tokenizer.eos_token_id
        if fallback is None:
            raise RuntimeError("tokenizer produced no tokens and has no eos_token_id fallback")
        token_ids = [int(fallback)]
    repeats = (seqlen + len(token_ids) - 1) // len(token_ids)
    one = (token_ids * repeats)[:seqlen]
    tensor = torch.tensor([one] * batch_size, dtype=torch.long, device=device)
    return tensor


def _load_model_and_tokenizer(args: argparse.Namespace, spec: ModelSpec, torch: Any) -> tuple[Any, Any, Any | None]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    common_tokenizer_kwargs = {
        "trust_remote_code": args.trust_remote_code,
        "local_files_only": args.local_files_only,
    }
    tokenizer = AutoTokenizer.from_pretrained(str(spec.path), **common_tokenizer_kwargs)
    if getattr(tokenizer, "pad_token_id", None) is None and getattr(tokenizer, "eos_token_id", None) is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    wrapper = None
    dtype = _dtype_from_name(torch, args.dtype)
    if args.loader == "gptqmodel":
        from gptqmodel import GPTQModel

        wrapper = GPTQModel.load(
            str(spec.path),
            device=args.device,
            backend=args.gptq_backend,
            trust_remote_code=args.trust_remote_code,
        )
        model = wrapper.model
    else:
        kwargs: dict[str, Any] = {
            "trust_remote_code": args.trust_remote_code,
            "local_files_only": args.local_files_only,
            "low_cpu_mem_usage": True,
        }
        if dtype == "auto":
            kwargs["torch_dtype"] = "auto"
        else:
            # Existing repository evaluators use the modern Transformers
            # ``dtype`` argument; fall back to ``torch_dtype`` for older builds.
            kwargs["dtype"] = dtype
        try:
            model = AutoModelForCausalLM.from_pretrained(str(spec.path), **kwargs)
        except TypeError:
            if "dtype" in kwargs:
                kwargs["torch_dtype"] = kwargs.pop("dtype")
            model = AutoModelForCausalLM.from_pretrained(str(spec.path), **kwargs)
        model = model.to(torch.device(args.device))

    model.eval()
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    return tokenizer, model, wrapper


def _memory_snapshot(torch: Any, device_index: int) -> dict[str, int]:
    return {
        "allocated_bytes": int(torch.cuda.memory_allocated(device_index)),
        "reserved_bytes": int(torch.cuda.memory_reserved(device_index)),
        "max_allocated_bytes": int(torch.cuda.max_memory_allocated(device_index)),
        "max_reserved_bytes": int(torch.cuda.max_memory_reserved(device_index)),
    }


def _synchronize(torch: Any) -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def benchmark_one(args: argparse.Namespace, spec: ModelSpec, torch: Any) -> dict[str, Any]:
    device_index = _cuda_device_index(args.device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device_index)
    before_load = _memory_snapshot(torch, device_index)

    load_started = time.perf_counter()
    tokenizer, model, wrapper = _load_model_and_tokenizer(args, spec, torch)
    _synchronize(torch)
    load_seconds = time.perf_counter() - load_started
    after_load = _memory_snapshot(torch, device_index)

    input_ids = _make_input_ids(
        tokenizer,
        torch,
        text=args.prompt_text,
        seqlen=args.prefill_seqlen,
        batch_size=args.batch_size,
        device=args.device,
    )

    warmup_latencies_ms: list[float] = []
    torch.cuda.reset_peak_memory_stats(device_index)
    with torch.inference_mode():
        for _ in range(args.warmup_iters):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            _synchronize(torch)
            start.record()
            _ = model(input_ids=input_ids, use_cache=False)
            end.record()
            _synchronize(torch)
            warmup_latencies_ms.append(float(start.elapsed_time(end)))

        measured_latencies_ms: list[float] = []
        for _ in range(args.measure_iters):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            _synchronize(torch)
            start.record()
            _ = model(input_ids=input_ids, use_cache=False)
            end.record()
            _synchronize(torch)
            measured_latencies_ms.append(float(start.elapsed_time(end)))

    after_eval = _memory_snapshot(torch, device_index)
    tokens_per_prefill = int(args.batch_size * args.prefill_seqlen)
    mean_latency_ms = float(statistics.fmean(measured_latencies_ms))
    token_throughput_per_second = tokens_per_prefill / (mean_latency_ms / 1000.0)

    config = _load_json_if_present(spec.path / "config.json") or {}
    quantization_config = _load_json_if_present(spec.path / "quantization_config.json")
    result = {
        "label": spec.label,
        "path": str(spec.path),
        "selected_blocks": spec.blocks,
        "loader": args.loader,
        "gptq_backend": args.gptq_backend if args.loader == "gptqmodel" else None,
        "dtype": args.dtype,
        "load_seconds": load_seconds,
        "prefill": {
            "batch_size": args.batch_size,
            "seqlen": args.prefill_seqlen,
            "tokens_per_prefill": tokens_per_prefill,
            "warmup_iters": args.warmup_iters,
            "measure_iters": args.measure_iters,
            "warmup_latency_ms": warmup_latencies_ms,
            "latency_ms": measured_latencies_ms,
            "latency_mean_ms": mean_latency_ms,
            "latency_median_ms": float(statistics.median(measured_latencies_ms)),
            "latency_min_ms": float(min(measured_latencies_ms)),
            "latency_max_ms": float(max(measured_latencies_ms)),
            "token_throughput_per_second": token_throughput_per_second,
        },
        "cuda_memory": {
            "before_load": before_load,
            "after_load": after_load,
            "after_eval": after_eval,
            "peak_allocated_bytes": max(
                int(after_load["max_allocated_bytes"]),
                int(after_eval["max_allocated_bytes"]),
            ),
            "peak_reserved_bytes": max(
                int(after_load["max_reserved_bytes"]),
                int(after_eval["max_reserved_bytes"]),
            ),
        },
        "model_config": {
            "model_type": config.get("model_type"),
            "architectures": config.get("architectures"),
            "num_hidden_layers": config.get("num_hidden_layers"),
            "hidden_size": config.get("hidden_size"),
            "intermediate_size": config.get("intermediate_size"),
            "vocab_size": config.get("vocab_size"),
        },
        "quantization_config": quantization_config,
    }

    del input_ids, model, tokenizer, wrapper
    gc.collect()
    torch.cuda.empty_cache()
    _synchronize(torch)
    return result


def build_specs(args: argparse.Namespace) -> list[ModelSpec]:
    return [
        ModelSpec("Qwen3-8B anchor", _require_checkpoint(args.anchor_model, "anchor"), []),
        ModelSpec("Qwen3-8B B1 [35]", _require_checkpoint(args.b1_model, "B1 [35]"), [35]),
        ModelSpec("Qwen3-8B B4 [35,34]", _require_checkpoint(args.b4_model, "B4 [35,34]"), [35, 34]),
    ]


def main() -> None:
    args = parse_args()
    if args.warmup_iters < 0:
        raise ValueError("--warmup-iters must be non-negative")
    if args.measure_iters <= 0:
        raise ValueError("--measure-iters must be positive")

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for deployment latency benchmarking")
    if args.require_single_visible_gpu and torch.cuda.device_count() != 1:
        raise RuntimeError(
            f"expected exactly one visible CUDA device, got {torch.cuda.device_count()}; "
            "set CUDA_VISIBLE_DEVICES to one GPU or pass --no-require-single-visible-gpu"
        )
    device_index = _cuda_device_index(args.device)
    torch.cuda.set_device(device_index)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    specs = build_specs(args)
    output = (args.output or _default_output_path()).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output JSON: {output}")

    started_utc = datetime.now(timezone.utc).isoformat()
    payload: dict[str, Any] = {
        "benchmark": "deployment_latency_qwen3_8b_anchor_b1_b4",
        "started_utc": started_utc,
        "source_model": str(args.source_model),
        "project_root": str(PROJECT_ROOT),
        "environment": {
            "hostname": platform.node(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "device": args.device,
            "device_name": torch.cuda.get_device_name(device_index),
        },
        "run_config": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "models": [],
    }

    for spec in specs:
        payload["models"].append(benchmark_one(args, spec, torch))
        payload["last_completed_label"] = spec.label
        output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    payload["finished_utc"] = datetime.now(timezone.utc).isoformat()
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "models": [asdict(spec) for spec in specs]}, indent=2, default=str))


if __name__ == "__main__":
    main()
