#!/usr/bin/env python3
"""Meta-device coverage check for the Qwen3.5 LightCompress adapter."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch.nn as nn
import torch
from accelerate import init_empty_weights
from transformers import AutoConfig, AutoModelForCausalLM
from qwen35_lightcompress_entrypoint import (
    _pad_auto_clip_output_rows,
    _prepare_ragged_auto_clip_inputs,
)
from research_propagation.quantize_gptqmodel_v7_baseline import QWEN35_LAYER_GROUPS


def load_adapter(path: Path, external_root: Path):
    sys.path.insert(0, str(external_root.resolve()))
    import llmc.models.qwen3  # noqa: F401

    spec = importlib.util.spec_from_file_location("perblock_qwen35_lightcompress_adapter", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load adapter: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.Qwen3_5


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--external-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    ragged = {
        "proj": [torch.ones((1, 335, 4)), torch.ones((1, 1043, 4))]
    }
    masks = [torch.ones((1, 335)), torch.ones((1, 1043))]
    prepared, prepared_masks = _prepare_ragged_auto_clip_inputs(ragged, masks)
    assert len(prepared["proj"]) == 1
    assert prepared["proj"][0].shape == (1, 1378, 4)
    assert prepared_masks[0].numel() == 1378
    replacement = torch.zeros((1, 1378, 4))
    prepared["proj"][0] = replacement
    assert prepared["proj"][0] is replacement

    small_weight = torch.arange(32 * 4).reshape(32, 4)
    padded_weight, original_rows = _pad_auto_clip_output_rows(small_weight)
    assert original_rows == 32
    assert padded_weight.shape == (64, 4)
    assert torch.equal(padded_weight[:32], small_weight)
    aligned_weight, aligned_rows = _pad_auto_clip_output_rows(torch.ones((64, 4)))
    assert aligned_rows == 64 and aligned_weight.shape == (64, 4)

    equal = {"proj": [torch.ones((1, 335, 4)), torch.ones((1, 335, 4))]}
    unchanged, unchanged_masks = _prepare_ragged_auto_clip_inputs(equal, masks)
    assert unchanged["proj"] is equal["proj"]
    assert unchanged_masks is masks

    adapter_class = load_adapter(Path(__file__).with_name("qwen35_lightcompress_adapter.py"), args.external_root)
    config = AutoConfig.from_pretrained(str(args.model), trust_remote_code=True)
    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(config, trust_remote_code=True)

    adapter = object.__new__(adapter_class)
    adapter.model = model
    # BaseModel.build_model obtains the AutoConfig root directly; the loaded
    # language submodel's `.config` is already Qwen3_5TextConfig.
    adapter.model_config = adapter_class.resolve_text_config(config)
    adapter.blocks = model.model.layers
    if not all(
        hasattr(adapter.model_config, name)
        for name in ("hidden_size", "num_attention_heads", "intermediate_size")
    ):
        raise AssertionError("resolved Qwen3.5 text config is missing language dimensions")

    layer_type_counts: dict[str, int] = {}
    linear_count = 0
    for idx, block in enumerate(adapter.blocks):
        block_type = "full_attention" if hasattr(block, "self_attn") else "linear_attention"
        layer_type_counts[block_type] = layer_type_counts.get(block_type, 0) + 1
        subsets = adapter.get_subsets_in_block(block)
        covered = [name for subset in subsets for name in subset["layers"]]
        expected = [name for name, module in block.named_modules() if isinstance(module, nn.Linear)]
        if len(covered) != len(set(covered)):
            raise AssertionError(f"duplicate Linear coverage in layer {idx}: {covered}")
        if set(covered) != set(expected):
            raise AssertionError(
                f"Linear coverage mismatch in layer {idx}; missing={sorted(set(expected)-set(covered))}; "
                f"extra={sorted(set(covered)-set(expected))}"
            )
        linear_count += len(covered)

        gptq_covered = []
        for group in QWEN35_LAYER_GROUPS:
            for name in group:
                try:
                    module = block.get_submodule(name)
                except AttributeError:
                    continue
                if isinstance(module, nn.Linear):
                    gptq_covered.append(name)
        if len(gptq_covered) != len(set(gptq_covered)) or set(gptq_covered) != set(expected):
            raise AssertionError(f"GPTQModel layer coverage mismatch at layer {idx}")

    result = {
        "model": str(args.model),
        "model_type": getattr(config, "model_type", None),
        "layer_count": len(adapter.blocks),
        "layer_type_counts": layer_type_counts,
        "covered_linear_modules": linear_count,
        "meta_device_only": True,
        "coverage_passed": True,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
