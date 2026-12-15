"""Run the frozen fused-SPCR pipeline with Qwen3.5 per-layer replay contexts.

Qwen3.5 alternates linear- and full-attention decoder blocks.  Exact
counterfactual validation must therefore replay every suffix layer with the
arguments captured at that layer's own anchor forward.  The generic fused
runner already captures those records for its full-model cotangents; this
adapter carries them into candidate validation without changing the
homogeneous-model path.
"""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CODE_ROOT = PROJECT_ROOT / "code"
RUNTIME_CODE_ROOT = CODE_ROOT / "table_fill_runtime_20261021" / "code"
# The server's audited frozen runner and its pinned dependencies live in the
# runtime snapshot. Prefer that package when this adapter is launched from the
# working-tree path, while keeping the working tree available as a fallback.
for import_root in (CODE_ROOT, RUNTIME_CODE_ROOT):
    root_text = str(import_root)
    if root_text in sys.path:
        sys.path.remove(root_text)
    sys.path.insert(0, root_text)

from research_propagation import run_spcr_fused_objective_ablation_20261021 as fused  # noqa: E402


def _patch_qwen35_mixed_replay(base: Any) -> None:
    """Preserve anchor FP modules and pass mixed-decoder replay records."""
    from contextvars import ContextVar
    import json
    import torch

    from research_propagation import probe_tcap_suffix_counterfactual as tcap
    from research_propagation.probe_tcap_suffix_counterfactual import (
        _as_hidden,
        _has_mixed_layer_types,
        suffix_counterfactual_nll,
        tree_detach_to,
    )

    original_construct_candidate = base.RealGpuBackend.construct_candidate
    original_score_fold = base.RealCandidate.score_fold
    original_close = base.RealCandidate.close
    original_configure_w3_linears = tcap.configure_w3_linears
    excluded_fp_modules: ContextVar[frozenset[str]] = ContextVar(
        "qwen35_anchor_fp_module_exclusions", default=frozenset()
    )

    def configure_anchor_compatible_w3(block: Any, *, bits: int, group_size: int) -> int:
        return original_configure_w3_linears(
            block,
            bits=bits,
            group_size=group_size,
            exclude_module_names=excluded_fp_modules.get(),
        )

    def anchor_fp_names(self: Any, block: int) -> frozenset[str]:
        cache = getattr(self, "_qwen35_anchor_fp_modules_by_block", None)
        if cache is None:
            config_path = Path(self.args.anchor) / "config.json"
            config = json.loads(config_path.read_text(encoding="utf-8"))
            quantization = config.get("quantization_config") or {}
            if (
                quantization.get("quant_method") != "auto-round"
                or int(quantization.get("bits", -1)) != 3
                or int(quantization.get("group_size", -1)) != 128
            ):
                raise ValueError("Qwen3.5 SPCR requires the declared AutoRound W3A16/G128 anchor")
            cache = {}
            for name, settings in (quantization.get("extra_config") or {}).items():
                if not isinstance(settings, dict):
                    continue
                parts = str(name).split(".")
                if len(parts) < 4 or parts[:2] != ["model", "layers"]:
                    continue
                if int(settings.get("bits", -1)) == 16 or settings.get("data_type") == "fp":
                    layer = int(parts[2])
                    cache.setdefault(layer, set()).add(".".join(parts[3:]))
            if not cache:
                raise ValueError("Qwen3.5 AutoRound config declares no full-precision block modules")
            cache = {layer: frozenset(names) for layer, names in cache.items()}
            self._qwen35_anchor_fp_modules_by_block = cache
        return self._qwen35_anchor_fp_modules_by_block.get(int(block), frozenset())

    def construct_candidate(self: Any, block: int) -> Any:
        exclusions = anchor_fp_names(self, block)
        token = excluded_fp_modules.set(exclusions)
        try:
            candidate = original_construct_candidate(self, block)
        finally:
            excluded_fp_modules.reset(token)
        shared = getattr(candidate, "_shared", None)
        if isinstance(shared, dict) and exclusions:
            shared["anchor_fp_module_exclusions"] = sorted(exclusions)
        if _has_mixed_layer_types(self.anchor):
            contexts = getattr(self, "anchor_contexts", None)
            if not isinstance(contexts, list) or len(contexts) != len(candidate._anchor_records):
                raise RuntimeError("mixed-decoder candidate lacks complete per-fold anchor contexts")
            candidate._layer_contexts_per_fold = contexts
        return candidate

    def score_fold(self: Any, fold_index: int) -> dict[str, Any]:
        contexts = getattr(self, "_layer_contexts_per_fold", None)
        if contexts is None:
            return original_score_fold(self, fold_index)
        if fold_index < 0 or fold_index >= len(contexts):
            raise ValueError("validation fold index outside mixed-decoder context set")

        anchor_record = self._anchor_records[fold_index]
        task_input = self._task_inputs[fold_index].to(self._device)
        with torch.no_grad():
            anchor_args = tree_detach_to(anchor_record["args"], self._device)
            anchor_kwargs = tree_detach_to(anchor_record["kwargs"], self._device)
            replacement = _as_hidden(self._candidate_block(*anchor_args, **anchor_kwargs)).detach()
            anchor_nll = float(self._anchor_nlls[fold_index])
            counterfactual_nll = suffix_counterfactual_nll(
                self._anchor,
                block_index=self.block,
                replacement_hidden=replacement,
                input_ids=task_input,
                layer_kwargs=anchor_kwargs,
                layer_contexts=contexts[fold_index],
            )

        return {
            "anchor_nll": anchor_nll,
            "counterfactual_nll": counterfactual_nll,
            "nll_gain": anchor_nll - counterfactual_nll,
            "linearized_suffix": False,
            "suffix_context_protocol": "qwen35_per_layer_mixed_attention_replay",
            **self._shared,
        }

    def close(self: Any) -> None:
        original_close(self)
        if hasattr(self, "_layer_contexts_per_fold"):
            del self._layer_contexts_per_fold

    base.RealGpuBackend.construct_candidate = construct_candidate
    base.RealCandidate.score_fold = score_fold
    base.RealCandidate.close = close
    tcap.configure_w3_linears = configure_anchor_compatible_w3


def main() -> None:
    base = fused._load_base_runner()
    fused._patch_runner(base)
    _patch_qwen35_mixed_replay(base)
    base.main()


if __name__ == "__main__":
    main()
