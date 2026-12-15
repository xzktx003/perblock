#!/usr/bin/env python3
"""CPU-only preflight for Qwen3.5-9B public-baseline support.

This script intentionally does not instantiate the model, quantize weights, run
lm-eval, or touch CUDA.  It reads Hugging Face config files and safetensors
headers only, then reports whether the repository's existing baseline paths look
ready for Qwen3.5-9B or need adapter work first.
"""

from __future__ import annotations

import argparse
import collections
import importlib.metadata
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable

from safetensors import safe_open


DEFAULT_MODEL = Path("/data01/datasets/Qwen3.5-9B")
DEFAULT_LIGHTCOMPRESS_ROOT = Path("/tmp/perblock_lightcompress.c4s6Zb")
STANDARD_QWEN3_RE = re.compile(
    r"^model\.layers\.\d+\."
    r"(?:self_attn\.(?:q|k|v|o)_proj|mlp\.(?:gate|up|down)_proj)\.weight$"
)
QWEN35_LANGUAGE_RE = re.compile(
    r"^model\.language_model\.layers\.\d+\."
    r"(?:self_attn\.(?:q|k|v|o)_proj|"
    r"linear_attn\.(?:in_proj_qkv|in_proj_z|out_proj|in_proj_[ab]|conv1d)|"
    r"mlp\.(?:gate|up|down)_proj)\.weight$"
)
SIX_TASKS = (
    "arc_challenge",
    "arc_easy",
    "hellaswag",
    "lambada_openai",
    "piqa",
    "winogrande",
)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def checkpoint_weight_names(model_dir: Path) -> list[str]:
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        index = read_json(index_path)
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"invalid or empty weight_map in {index_path}")
        return sorted(str(name) for name in weight_map)

    names: list[str] = []
    files = sorted(model_dir.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no safetensors checkpoint found under {model_dir}")
    for path in files:
        with safe_open(path, framework="pt", device="cpu") as handle:
            names.extend(str(name) for name in handle.keys())
    return sorted(names)


def checkpoint_files(model_dir: Path) -> list[Path]:
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        index = read_json(index_path)
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"invalid or empty weight_map in {index_path}")
        return [model_dir / name for name in sorted(set(map(str, weight_map.values())))]
    files = sorted(model_dir.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no safetensors checkpoint found under {model_dir}")
    return files


def count_safetensors_headers(files: Iterable[Path]) -> dict[str, Any]:
    parameter_count = 0
    tensor_count = 0
    dtypes: set[str] = set()
    seen: set[str] = set()
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(f"missing checkpoint shard: {path}")
        with safe_open(path, framework="pt", device="cpu") as handle:
            for name in handle.keys():
                if name in seen:
                    raise ValueError(f"duplicate tensor name across shards: {name}")
                seen.add(str(name))
                tensor = handle.get_slice(name)
                parameter_count += math.prod(int(dim) for dim in tensor.get_shape())
                tensor_count += 1
                dtypes.add(str(tensor.get_dtype()))
    return {
        "file_count": len(list(files)) if not isinstance(files, list) else len(files),
        "tensor_count": tensor_count,
        "stored_parameter_count": parameter_count,
        "stored_parameter_billions": parameter_count / 1_000_000_000,
        "dtypes": sorted(dtypes),
    }


def package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "missing"


def transformers_mapping_probe(model_dir: Path) -> dict[str, Any]:
    try:
        from transformers import AutoConfig, AutoModelForCausalLM

        config = AutoConfig.from_pretrained(str(model_dir), trust_remote_code=True)
        mapped = AutoModelForCausalLM._model_mapping[type(config)]  # noqa: SLF001
        return {
            "status": "mapped",
            "config_class": f"{type(config).__module__}.{type(config).__name__}",
            "causal_lm_class": f"{mapped.__module__}.{mapped.__name__}",
        }
    except Exception as exc:  # pragma: no cover - diagnostic payload path
        return {
            "status": "failed",
            "error_type": type(exc).__name__,
            "error": str(exc),
        }


def lightcompress_probe(root: Path) -> dict[str, Any]:
    if not root.exists():
        return {"status": "missing", "root": str(root)}
    models_dir = root / "llmc" / "models"
    quant_dir = root / "llmc" / "compression" / "quantization"
    files = {
        "qwen3": models_dir / "qwen3.py",
        "qwen3moe": models_dir / "qwen3moe.py",
        "qwen3_5": models_dir / "qwen3_5.py",
        "omniq": quant_dir / "omniq.py",
        "tesseraq": quant_dir / "tesseraq.py",
    }
    commit = None
    try:
        commit = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        commit = "unavailable"
    return {
        "status": "present",
        "root": str(root),
        "commit": commit,
        "adapter_files": {key: path.is_file() for key, path in files.items()},
        "qwen3_5_mentions": {
            key: ("qwen3_5" in path.read_text(encoding="utf-8", errors="ignore"))
            if path.is_file()
            else False
            for key, path in files.items()
        },
    }


def architecture_summary(config: dict[str, Any]) -> dict[str, Any]:
    text = config.get("text_config") if isinstance(config.get("text_config"), dict) else {}
    vision = config.get("vision_config") if isinstance(config.get("vision_config"), dict) else {}
    layer_types = text.get("layer_types")
    layer_type_counts = collections.Counter(layer_types) if isinstance(layer_types, list) else {}
    return {
        "root_model_type": config.get("model_type"),
        "root_architectures": config.get("architectures"),
        "text_model_type": text.get("model_type"),
        "vision_model_type": vision.get("model_type"),
        "hidden_size": text.get("hidden_size", config.get("hidden_size")),
        "intermediate_size": text.get("intermediate_size", config.get("intermediate_size")),
        "num_hidden_layers": text.get("num_hidden_layers", config.get("num_hidden_layers")),
        "num_attention_heads": text.get("num_attention_heads", config.get("num_attention_heads")),
        "num_key_value_heads": text.get("num_key_value_heads", config.get("num_key_value_heads")),
        "layer_type_counts": dict(sorted(layer_type_counts.items())),
        "has_vision_config": bool(vision),
        "has_linear_attention": "linear_attention" in layer_type_counts,
        "has_mtp": bool(text.get("mtp_num_hidden_layers")),
        "tie_word_embeddings": config.get("tie_word_embeddings"),
        "vocab_size": text.get("vocab_size", config.get("vocab_size")),
    }


def module_name_summary(weight_names: list[str]) -> dict[str, Any]:
    layer_modules: collections.Counter[str] = collections.Counter()
    prefixes: collections.Counter[str] = collections.Counter()
    for name in weight_names:
        prefixes[name.split(".", 1)[0]] += 1
        match = re.match(r"model\.language_model\.layers\.\d+\.([^.]+)\.([^.]+)", name)
        if match:
            layer_modules[f"{match.group(1)}.{match.group(2)}"] += 1
    standard_matches = [name for name in weight_names if STANDARD_QWEN3_RE.match(name)]
    qwen35_matches = [name for name in weight_names if QWEN35_LANGUAGE_RE.match(name)]
    return {
        "top_level_prefix_counts": dict(sorted(prefixes.items())),
        "language_layer_module_counts": dict(sorted(layer_modules.items())),
        "standard_qwen3_quant_weight_matches": len(standard_matches),
        "qwen35_language_quant_weight_matches": len(qwen35_matches),
        "sample_weight_names": weight_names[:20],
    }


def support_table(
    arch: dict[str, Any],
    modules: dict[str, Any],
    tf_probe: dict[str, Any],
    lc_probe: dict[str, Any],
) -> list[dict[str, Any]]:
    qwen35 = arch["root_model_type"] == "qwen3_5" or arch["text_model_type"] == "qwen3_5_text"
    language_prefix = modules["qwen35_language_quant_weight_matches"] > 0
    standard_prefix = modules["standard_qwen3_quant_weight_matches"] > 0
    lc_has_adapter = bool(lc_probe.get("adapter_files", {}).get("qwen3_5"))
    lc_qwen3_only = bool(lc_probe.get("adapter_files", {}).get("qwen3")) and not lc_has_adapter

    shared_blocker = (
        "checkpoint is Qwen3.5 multimodal/conditional-generation with nested "
        "model.language_model layers, linear-attention blocks, vision_config, and MTP; "
        "existing Qwen3 public-baseline configs assume model.layers.* decoder blocks"
    )
    table = [
        {
            "method": "RTN via AutoRound iters=0",
            "status": "adapter_probe_required" if qwen35 and language_prefix else "unknown",
            "cpu_preflight": "Transformers CausalLM mapping exists"
            if tf_probe["status"] == "mapped"
            else "Transformers CausalLM mapping failed",
            "blocker_or_risk": shared_blocker
            if qwen35 and not standard_prefix
            else "standard Qwen3 naming detected",
        },
        {
            "method": "AutoRound trained baseline",
            "status": "adapter_probe_required" if qwen35 and language_prefix else "unknown",
            "cpu_preflight": "local auto_round importable with PYTHONPATH=code; no model instantiated",
            "blocker_or_risk": "AutoRound block discovery/audit patterns must be confirmed on qwen3_5_text before GPU launch",
        },
        {
            "method": "GPTQ / GPTQModel",
            "status": "loader_probe_required",
            "cpu_preflight": f"gptqmodel package: {package_version('gptqmodel')}",
            "blocker_or_risk": "repository evaluators support --loader gptqmodel for completed checkpoints, but quantization support for qwen3_5_text has not been proven",
        },
        {
            "method": "AWQ via LightCompress",
            "status": "blocked_adapter_needed" if lc_qwen3_only else "unknown",
            "cpu_preflight": "LightCompress has Qwen3 adapter but no Qwen3.5 adapter"
            if lc_qwen3_only
            else "LightCompress adapter state unclear",
            "blocker_or_risk": shared_blocker,
        },
        {
            "method": "OmniQuant via LightCompress",
            "status": "blocked_adapter_needed" if lc_qwen3_only else "unknown",
            "cpu_preflight": "LightCompress OmniQuant path is external and CUDA blockwise; not run",
            "blocker_or_risk": "OmniQuant model-type gates and position-id handling must be audited for Qwen3.5 linear attention",
        },
        {
            "method": "TesseraQ via LightCompress",
            "status": "blocked_adapter_needed" if lc_qwen3_only else "unknown",
            "cpu_preflight": "LightCompress TesseraQ path is external and CUDA blockwise; not run",
            "blocker_or_risk": "TesseraQ subset definitions must cover linear_attn modules, not only self_attn q/k/v/o projections",
        },
        {
            "method": "current method (QDQ/DPRQ/consumer-projected AutoRound)",
            "status": "blocked_adapter_needed",
            "cpu_preflight": "existing scripts reference model.layers.* block names and AutoRound CausalLM flow",
            "blocker_or_risk": "candidate block names, effective-bit audit regex, and optional force-LLM mode need qwen3_5-specific validation",
        },
    ]
    return table


def command_templates(model_dir: Path) -> dict[str, str]:
    model = str(model_dir)
    tasks = ",".join(SIX_TASKS)
    return {
        "cpu_preflight": (
            "PYTHONPATH=code python code/public_baselines/preflight_qwen35_9b_support.py "
            f"--model {model} "
            "--output code/public_baselines/results/qwen35_9b_preflight_$(date +%Y%m%d-%H%M%S).json"
        ),
        "identity_header_only": (
            "PYTHONPATH=code python code/research_propagation/model_identity.py "
            f"--model {model} --model-tag qwen3p5_9b "
            "--output code/public_baselines/results/qwen35_9b_model_identity_$(date +%Y%m%d-%H%M%S).json "
            "--require-size-tag"
        ),
        "eval_ppl_after_checkpoint_exists": (
            "PYTHONPATH=code python code/research_propagation/evaluate_ppl.py "
            "--model <QUANTIZED_OR_FP_CHECKPOINT> --output <RESULT_DIR>/wikitext2_ppl_full.json "
            "--dataset wikitext2 --split test --seqlen 2048 --device cuda:0 --dtype bfloat16 "
            "--trust-remote-code"
        ),
        "eval_six_tasks_after_checkpoint_exists": (
            "PYTHONPATH=code python code/research_propagation/evaluate_six_tasks.py "
            "--model <QUANTIZED_OR_FP_CHECKPOINT> --model-key qwen35_9b_<method> "
            "--output <RESULT_DIR>/six_tasks_full.json --device cuda:0 --dtype bfloat16 "
            "--batch-size 8 --trust-remote-code"
        ),
        "lm_eval_direct_after_checkpoint_exists": (
            "lm_eval --model hf "
            f"--model_args pretrained=<QUANTIZED_OR_FP_CHECKPOINT>,trust_remote_code=True,dtype=bfloat16 "
            f"--tasks {tasks} --device cuda:0 --batch_size 8 --output_path <RESULT_DIR>/lm_eval"
        ),
        "autoround_rtn_candidate_after_adapter_probe": (
            "PYTHONPATH=code auto-round "
            f"--model {model} --scheme W3A16 --bits 3 --group_size 128 --iters 0 "
            "--nsamples 1 --seqlen 2048 --format auto_round --trust_remote_code "
            "--device_map auto --output_dir <CHECKPOINT_DIR>"
        ),
        "autoround_current_method_after_adapter_probe": (
            "PYTHONPATH=code python code/research_propagation/quantize_consumer_projected.py "
            f"--model {model} --bits 3 --group-size 128 --seqlen 2048 --nsamples 128 "
            "--iters 200 --batch-size 8 --trust-remote-code --device-map auto "
            "--force-llm-mode --output-dir <CHECKPOINT_DIR>"
        ),
        "lightcompress_note": (
            "Do not run existing run_lightcompress_awq_qwen3_w3_20261001.sh for Qwen3.5-9B as-is; "
            "first add a Qwen3.5 adapter/config that maps model.language_model.layers and linear_attn modules."
        ),
    }


def build_report(args: argparse.Namespace) -> dict[str, Any]:
    model_dir = args.model.resolve()
    config = read_json(model_dir / "config.json")
    files = checkpoint_files(model_dir)
    names = checkpoint_weight_names(model_dir)
    arch = architecture_summary(config)
    modules = module_name_summary(names)
    tf_probe = transformers_mapping_probe(model_dir)
    lc_probe = lightcompress_probe(args.lightcompress_root)
    table = support_table(arch, modules, tf_probe, lc_probe)
    return {
        "schema_version": 1,
        "preflight_kind": "cpu_metadata_only_no_model_instantiation",
        "model_path": str(model_dir),
        "environment": {
            "python": sys.version.split()[0],
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
            "packages": {
                "torch": package_version("torch"),
                "transformers": package_version("transformers"),
                "safetensors": package_version("safetensors"),
                "auto_round": package_version("auto_round"),
                "gptqmodel": package_version("gptqmodel"),
                "autoawq": package_version("autoawq"),
                "lm_eval": package_version("lm_eval"),
                "datasets": package_version("datasets"),
            },
        },
        "architecture": arch,
        "checkpoint": {
            **count_safetensors_headers(files),
            "checkpoint_files": [path.name for path in files],
        },
        "module_names": modules,
        "transformers_probe": tf_probe,
        "lightcompress_probe": lc_probe,
        "method_support": table,
        "commands": command_templates(model_dir),
        "decision": {
            "safe_to_start_gpu_experiments": False,
            "reason": (
                "CPU preflight found Qwen3.5-specific architecture/naming that does not match "
                "the existing Qwen3 public-baseline adapter assumptions. Add or validate adapters "
                "with a tiny GPU smoke test before formal RTN/AutoRound/GPTQ/AWQ/OmniQuant/TesseraQ/current-method runs."
            ),
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--lightcompress-root", type=Path, default=DEFAULT_LIGHTCOMPRESS_ROOT)
    parser.add_argument("--output", type=Path, help="Optional JSON report path.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = build_report(args)
    text = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
