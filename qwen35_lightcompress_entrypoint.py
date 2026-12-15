#!/usr/bin/env python3
"""Bootstrap the repository-owned Qwen3.5 adapter, then run LightCompress."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import runpy
import sys


class _FlattenedActivationBatch:
    """Lazily merge ragged calibration activations as a valid-token stream."""

    def __init__(self, batches):
        self._batches = batches
        self._merged = None

    def __len__(self):
        return 1

    def __getitem__(self, index):
        if index != 0:
            raise IndexError(index)
        if self._merged is not None:
            return self._merged
        import torch

        flattened = [batch.reshape(-1, batch.shape[-1]) for batch in self._batches]
        self._merged = torch.cat(flattened, dim=0).unsqueeze(0)
        return self._merged

    def __setitem__(self, index, value):
        if index != 0:
            raise IndexError(index)
        self._merged = value


def _prepare_ragged_auto_clip_inputs(input_features, padding_masks):
    """Avoid upstream AutoClip's dim-1 concat on variable-length samples.

    AutoClip only needs token/hidden pairs, so merging on the token axis is
    equivalent for fixed-length inputs and safely preserves every token when
    calibration examples have different lengths.
    """
    prepared = input_features.copy()
    sample_lengths = None
    has_ragged_features = False
    for name, batches in input_features.items():
        if len(batches) < 2:
            continue
        lengths = tuple(int(batch.shape[-2]) for batch in batches)
        if len(set(lengths)) > 1:
            if sample_lengths is not None and lengths != sample_lengths:
                raise ValueError("Qwen3.5 calibration feature lengths disagree across modules")
            sample_lengths = lengths
            prepared[name] = _FlattenedActivationBatch(batches)
            has_ragged_features = True

    if not has_ragged_features or not padding_masks:
        return prepared, padding_masks
    if sample_lengths is None or len(padding_masks) != len(sample_lengths):
        raise ValueError("Qwen3.5 ragged calibration masks do not match activation samples")

    import torch

    combined_mask = torch.cat([mask.reshape(-1) for mask in padding_masks], dim=0).unsqueeze(0)
    return prepared, [combined_mask]


def _install_ragged_auto_clip_compat() -> None:
    from llmc.compression.quantization.auto_clip import AutoClipper

    if getattr(AutoClipper, "_perblock_ragged_qwen35", False):
        return
    original_run = AutoClipper.run

    def run(self, block, block_idx, input_feat, n_sample_token):
        original_masks = self.padding_mask
        prepared, masks = _prepare_ragged_auto_clip_inputs(input_feat, original_masks)
        self.padding_mask = masks
        try:
            return original_run(self, block, block_idx, prepared, n_sample_token)
        finally:
            self.padding_mask = original_masks

    AutoClipper.run = run
    AutoClipper._perblock_ragged_qwen35 = True


def main() -> None:
    external_root = Path(os.environ.get("LIGHTCOMPRESS_ROOT", Path.cwd())).resolve()
    repo_root = Path(__file__).resolve().parents[2]
    upstream_main = external_root / "llmc" / "__main__.py"
    if not upstream_main.is_file():
        raise FileNotFoundError(f"LightCompress checkout is missing: {external_root}")

    sys.path.insert(0, str(external_root))
    # Load the upstream Qwen3 registration and the Qwen3.5 adapter without
    # editing the external checkout or depending on its package __init__.
    import llmc.models.qwen3  # noqa: F401

    adapter_path = repo_root / "code" / "public_baselines" / "qwen35_lightcompress_adapter.py"
    spec = importlib.util.spec_from_file_location("perblock_qwen35_lightcompress_adapter", adapter_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load Qwen3.5 adapter from {adapter_path}")
    adapter = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = adapter
    spec.loader.exec_module(adapter)
    _install_ragged_auto_clip_compat()
    runpy.run_path(str(upstream_main), run_name="__main__")


if __name__ == "__main__":
    main()
