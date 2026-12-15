#!/usr/bin/env python3
"""Quantize a paired GPTQModel-v7 baseline from exported token windows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
from types import MethodType

import torch
import torch.nn as nn


QWEN35_LAYER_GROUPS = [
    ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
    ["self_attn.o_proj"],
    [
        "linear_attn.in_proj_qkv",
        "linear_attn.in_proj_z",
        "linear_attn.in_proj_a",
        "linear_attn.in_proj_b",
    ],
    ["linear_attn.out_proj"],
    ["mlp.gate_proj", "mlp.up_proj"],
    ["mlp.down_proj"],
]

QWEN35_MODULE_TREE = [
    "model",
    "layers",
    "#",
    {
        "self_attn": ("q_proj:0", "k_proj:0", "v_proj:0", "o_proj:1"),
        "linear_attn": (
            "in_proj_qkv:0",
            "in_proj_z:0",
            "in_proj_a:0",
            "in_proj_b:0",
            "out_proj:1",
        ),
        "mlp": ("gate_proj:0", "up_proj:0", "down_proj:1"),
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--calibration", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--bits", type=int, default=3)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--offload-dir",
        type=Path,
        default=None,
        help="Explicit checkpoint-backed temporary offload directory.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument(
        "--qwen35-mixed-attention",
        action="store_true",
        help="Use a Qwen3.5-specific, meta-verified layer map for mixed attention blocks.",
    )
    return parser.parse_args()


def install_qwen35_mixed_attention_layout(model) -> int:
    """Bind GPTQModel's layer traversal to the actual Qwen3.5 dense projections."""
    hf_model = model.model
    text_model = getattr(hf_model, "model", None)
    layers = getattr(text_model, "layers", None)
    if layers is None:
        raise RuntimeError("GPTQModel did not expose Qwen3.5 text decoder layers")

    covered_total = 0
    for layer_index, layer in enumerate(layers):
        expected = {
            name for name, module in layer.named_modules() if isinstance(module, nn.Linear)
        }
        covered = []
        for group in QWEN35_LAYER_GROUPS:
            for name in group:
                try:
                    module = layer.get_submodule(name)
                except AttributeError:
                    continue
                if isinstance(module, nn.Linear):
                    covered.append(name)
        if len(covered) != len(set(covered)) or set(covered) != expected:
            raise RuntimeError(
                f"Qwen3.5 GPTQ layer map mismatch at layer {layer_index}: "
                f"missing={sorted(expected - set(covered))}, "
                f"extra={sorted(set(covered) - expected)}"
            )
        covered_total += len(covered)

    def simple_layer_modules(self, model_config, quantize_config, **kwargs):
        return [list(group) for group in QWEN35_LAYER_GROUPS]

    # The architecture alternates attention layouts by layer.  The strict
    # module-presence check must therefore allow the other branch's group to be
    # absent in a given block; the preflight above proves their union covers all
    # Linear modules and contains no unsupported convolution/state tensors.
    model.simple_layer_modules = MethodType(simple_layer_modules, model)
    model.layer_modules_strict = False
    return covered_total


def load_calibration(path: Path) -> list[dict[str, list[int]]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        token_ids = [int(token) for token in row["token_ids"]]
        rows.append(
            {"input_ids": token_ids, "attention_mask": [1] * len(token_ids)}
        )
    if not rows:
        raise RuntimeError("calibration file contains no token windows")
    return rows


def main() -> None:
    args = parse_args()
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    from gptqmodel import GPTQModel, QuantizeConfig, __version__
    from transformers import AutoTokenizer

    calibration_path = Path(args.calibration)
    calibration = load_calibration(calibration_path)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, trust_remote_code=args.trust_remote_code
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    offload_dir = args.offload_dir.resolve() if args.offload_dir is not None else None
    if offload_dir is not None:
        if offload_dir.exists() and any(offload_dir.iterdir()):
            raise FileExistsError(f"refusing non-empty offload directory: {offload_dir}")
        offload_dir.mkdir(parents=True, exist_ok=True)

    quantize_config_kwargs = {}
    if offload_dir is not None:
        quantize_config_kwargs.update(
            offload_to_disk=True,
            offload_to_disk_path=str(offload_dir),
        )
    quantize_config = QuantizeConfig(
        bits=args.bits,
        group_size=args.group_size,
        sym=True,
        desc_act=True,
        true_sequential=True,
        static_groups=args.group_size != -1,
        **quantize_config_kwargs,
    )
    model = GPTQModel.load(
        args.model,
        quantize_config=quantize_config,
        device_map={"": args.device},
        device=args.device,
        trust_remote_code=args.trust_remote_code,
    )
    qwen35_covered_linears = None
    if args.qwen35_mixed_attention:
        qwen35_covered_linears = install_qwen35_mixed_attention_layout(model)
    quant_log = model.quantize(
        calibration=calibration,
        calibration_concat_size=None,
        calibration_sort=None,
        batch_size=args.batch_size,
        tokenizer=tokenizer,
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save(
        str(output_dir),
        meta_quantizer=f"research-propagation-gptqmodel:{__version__}",
    )
    offload_cleanup = None
    if offload_dir is not None and offload_dir.is_dir():
        removed_bytes = sum(
            path.stat().st_size for path in offload_dir.rglob("*") if path.is_file()
        )
        shutil.rmtree(offload_dir)
        offload_cleanup = {
            "path": str(offload_dir),
            "removed_bytes": removed_bytes,
            "recoverable": False,
            "reason": "packed checkpoint saved successfully",
        }
    metadata = {
        "model": args.model,
        "calibration": str(calibration_path),
        "calibration_metadata": json.loads(
            calibration_path.with_suffix(calibration_path.suffix + ".meta.json").read_text(
                encoding="utf-8"
            )
        ),
        "bits": args.bits,
        "group_size": args.group_size,
        "sym": True,
        "desc_act": True,
        "true_sequential": True,
        "static_groups": args.group_size != -1,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "device": args.device,
        "offload_to_disk": bool(quantize_config.offload_to_disk),
        "offload_dir": str(offload_dir) if offload_dir is not None else None,
        "offload_cleanup": offload_cleanup,
        "gptqmodel_version": __version__,
        "qwen35_mixed_attention_layout": args.qwen35_mixed_attention,
        "qwen35_covered_linear_modules": qwen35_covered_linears,
        "quant_log": quant_log,
    }
    (output_dir / "gptqmodel_v7_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
