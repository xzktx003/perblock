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


def _pad_auto_clip_output_rows(weight, alignment=64):
    """Pad only the internal row batch so upstream AutoClip's chunking divides evenly."""
    import torch

    rows = int(weight.shape[0])
    remainder = rows % alignment
    if remainder == 0:
        return weight, rows
    pad_rows = alignment - remainder
    indices = torch.arange(pad_rows, device=weight.device) % rows
    padded = torch.cat((weight, weight.index_select(0, indices)), dim=0)
    return padded, rows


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


def _groupwise_dot(inputs, weights):
    """Equivalent to broadcast multiply/sum without a large 4-D temporary."""
    import torch

    if inputs.ndim != 4 or weights.ndim != 4 or inputs.shape[0] != 1 or weights.shape[1] != 1:
        raise ValueError("AutoClip grouped input/weight shapes are invalid")
    if inputs.shape[2:] != weights.shape[2:]:
        raise ValueError("AutoClip input and weight group shapes do not match")
    return torch.einsum("btgd,ogd->otg", inputs, weights[:, 0])


def _memory_efficient_auto_clip_layer(
    self,
    block_idx,
    layer_name,
    w,
    inputs,
    n_grid=20,
    max_shrink=0.5,
    n_sample_token=512,
    eps=0.0,
):
    """Preserve AutoClip's search while avoiding its expanded multiply tensor."""
    import gc
    import torch

    assert w.dim() == 2
    group_size = self.wquantizer.group_size if self.wquantizer.granularity == "per_group" else w.shape[1]
    try:
        w = w.reshape(w.shape[0], 1, -1, group_size)
    except RuntimeError:
        w = self.wquantizer.reshape_tensor(w).reshape(w.shape[0], 1, -1, group_size)
    oc_batch_size = 256 if w.shape[0] % 256 == 0 else 64
    assert w.shape[0] % oc_batch_size == 0

    best_max_val_all, best_min_val_all = [], []
    for start in range(0, w.shape[0], oc_batch_size):
        weight = w[start : start + oc_batch_size]
        org_max_val = weight.abs().amax(dim=-1, keepdim=True) if self.clip_sym else weight.amax(dim=-1, keepdim=True)
        org_min_val = weight.amin(dim=-1, keepdim=True)
        best_max_val, best_min_val = org_max_val.clone(), org_min_val.clone()
        min_errs = torch.ones_like(org_max_val) * 1e9
        org_out_dict = {}
        for i_s in range(int(max_shrink * n_grid)):
            if i_s == 0 and self.clip_version == "v2" and not self.w_only:
                i_s += eps
            err_mean = 0
            for i in range(len(inputs)):
                inputs[i] = inputs[i].to(weight.device)
                x = inputs[i].view(-1, inputs[i].shape[-1])
                if self.padding_mask and self.padding_mask[i].numel() == x.shape[0]:
                    x = x[self.padding_mask[i].flatten().bool()]
                try:
                    x = x.reshape(1, x.shape[0], -1, group_size)
                except RuntimeError:
                    x = self.wquantizer.reshape_tensor(x).reshape(1, x.shape[0], -1, group_size)
                if n_sample_token is None:
                    n_sample_token = min(x.shape[1], 512)
                step_size = max(1, x.shape[1] // n_sample_token)
                x = x[:, 0::step_size]
                if i not in org_out_dict:
                    org_out_dict[i] = _groupwise_dot(x, weight)
                org_out = org_out_dict[i]

                max_val = org_max_val * (1 - i_s / n_grid)
                min_val = -max_val if self.clip_sym else org_min_val * (1 - i_s / n_grid)
                q_w = self.fake_quantize_weight(weight, min_val, max_val, org_min_val, org_max_val)
                q_x = self.fake_quantize_input(block_idx, x, layer_name)
                cur_out = _groupwise_dot(q_x, q_w)
                err = (cur_out - org_out).pow(2).mean(dim=1).view(min_errs.shape)
                err_mean += err
                del cur_out
            err_mean /= len(inputs)
            cur_best_idx = err_mean < min_errs
            min_errs[cur_best_idx] = err_mean[cur_best_idx]
            best_max_val[cur_best_idx] = max_val[cur_best_idx]
            best_min_val[cur_best_idx] = min_val[cur_best_idx]
        best_max_val_all.append(best_max_val)
        best_min_val_all.append(best_min_val)

    best_max_val = torch.cat(best_max_val_all, dim=0)
    best_min_val = torch.cat(best_min_val_all, dim=0)
    del org_out, org_out_dict
    gc.collect()
    torch.cuda.empty_cache()
    return best_max_val.squeeze(1), best_min_val.squeeze(1)


def _install_ragged_auto_clip_compat() -> None:
    from llmc.compression.quantization.auto_clip import AutoClipper
    import torch

    if getattr(AutoClipper, "_perblock_ragged_qwen35", False):
        return
    original_run = AutoClipper.run
    original_auto_clip_layer = AutoClipper.auto_clip_layer
    if os.environ.get("PERBLOCK_AWQ_MEMORY_EFFICIENT") == "1":
        original_auto_clip_layer = torch.no_grad()(_memory_efficient_auto_clip_layer)

    def auto_clip_layer(self, block_idx, layer_name, weight, inputs, *args, **kwargs):
        # AutoClip uses a fixed 64/256 output-row chunk. Qwen3.5 has 32-wide
        # linear-attention projections; duplicate rows only for this internal
        # batching, then discard their independent clipping thresholds. The
        # clipping error is reduced independently per output row, so padding
        # cannot change any retained row's threshold.
        padded, original_rows = _pad_auto_clip_output_rows(weight)
        if original_rows == padded.shape[0]:
            return original_auto_clip_layer(
                self, block_idx, layer_name, weight, inputs, *args, **kwargs
            )
        max_val, min_val = original_auto_clip_layer(
            self, block_idx, layer_name, padded, inputs, *args, **kwargs
        )
        return max_val[:original_rows], min_val[:original_rows]

    def run(self, block, block_idx, input_feat, n_sample_token):
        original_masks = self.padding_mask
        prepared, masks = _prepare_ragged_auto_clip_inputs(input_feat, original_masks)
        self.padding_mask = masks
        try:
            return original_run(self, block, block_idx, prepared, n_sample_token)
        finally:
            self.padding_mask = original_masks

    AutoClipper.run = run
    AutoClipper.auto_clip_layer = torch.no_grad()(auto_clip_layer)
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
