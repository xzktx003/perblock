#!/usr/bin/env python3
"""Run seed-42 W3A16/G128 AutoRound on frozen RedPajama role windows."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import time

import torch
from torch.utils.data import DataLoader, Dataset

from research_propagation.data_role_manifest import (
    UNIFIED_METHOD_20261021,
    assert_tokenizer_matches,
    load_manifest,
    tokens_for_role,
)


class TokenWindowDataset(Dataset):
    def __init__(self, windows: list[list[int]]) -> None:
        self.input_ids = torch.tensor(windows, dtype=torch.long)

    def __len__(self) -> int:
        return int(self.input_ids.shape[0])

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        # AutoRound replays decoder blocks directly, bypassing the model-level
        # 2D-to-4D causal-mask preparation. These fixed-length windows have no
        # padding, so omit the mask and let Qwen3.5 SDPA use is_causal=True.
        return {"input_ids": self.input_ids[index]}


def install_qwen35_unpadded_causal_mask_compatibility() -> None:
    """Drop AutoRound's synthetic terminal-token mask during direct block replay.

    AutoRound captures decoder blocks and replays them directly, bypassing the
    model-level 2D-to-4D causal-mask preparation. Its custom-dataset path makes
    a padding mask and then unconditionally masks the final token as a workaround
    for models that mishandle an all-ones mask. Our manifest contains full-length
    windows and is prechecked to contain no tokenizer pad IDs, so the only valid
    synthetic mask is ones everywhere except the final position. Validate that
    exact pattern, then drop it so SDPA uses the decoder's causal path.
    """
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer

    if getattr(Qwen3_5DecoderLayer, "_perblock_unpadded_mask_compat", False):
        return

    original_forward = Qwen3_5DecoderLayer.forward

    def forward_with_unpadded_mask(self, hidden_states, position_embeddings, attention_mask=None,
                                   position_ids=None, past_key_values=None, **kwargs):
        if (getattr(self, "block_type", None) == "full_attention"
                and attention_mask is not None and attention_mask.ndim == 2):
            expected_shape = tuple(hidden_states.shape[:2])
            if tuple(attention_mask.shape) != expected_shape:
                raise RuntimeError(
                    "Qwen3.5 direct-block calibration received an unsupported 2D attention mask: "
                    f"mask={tuple(attention_mask.shape)} hidden={expected_shape}"
                )
            if not getattr(self, "_perblock_unpadded_mask_verified", False):
                expected_mask = torch.ones_like(attention_mask)
                expected_mask[:, -1] = 0
                if not torch.equal(attention_mask, expected_mask):
                    zero_positions = (attention_mask == 0).nonzero(as_tuple=False)
                    raise RuntimeError(
                        "Qwen3.5 fixed-length calibration received an unexpected 2D mask; "
                        "expected AutoRound's all-valid mask with only its forced final-token "
                        f"sentinel masked, got zero_count={int((attention_mask == 0).sum().item())} "
                        f"zero_positions_sample={zero_positions[:8].tolist()}"
                    )
                self._perblock_unpadded_mask_verified = True
            attention_mask = None
        return original_forward(
            self, hidden_states, position_embeddings, attention_mask,
            position_ids, past_key_values, **kwargs
        )

    Qwen3_5DecoderLayer.forward = forward_with_unpadded_mask
    Qwen3_5DecoderLayer._perblock_unpadded_mask_compat = True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device-map", default="0")
    parser.add_argument("--bits", type=int, default=3)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--low-gpu-mem-usage", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument(
        "--force-llm-mode",
        action="store_true",
        help="Treat a prepared Qwen3.5 text-only checkpoint as a causal language model.",
    )
    parser.add_argument("--format", choices=("auto_round", "auto_gptq"), default="auto_round")
    args = parser.parse_args()

    if args.seed != 42 or args.bits != 3 or args.group_size != 128:
        raise SystemExit("registered anchor configuration is seed=42, W3A16/G128")
    if args.output_dir.exists():
        raise SystemExit(f"refusing to reuse output directory: {args.output_dir}")
    manifest = load_manifest(args.manifest, required_roles=("source_reconstruction",))
    if manifest.get("method") != UNIFIED_METHOD_20261021:
        raise SystemExit("anchor calibration requires the 2026-10-21 unified data-role manifest")
    assert_tokenizer_matches(manifest, args.model)
    role = manifest["roles"]["source_reconstruction"]
    windows = tokens_for_role(manifest, "source_reconstruction")
    if len(windows) != 320 or int(role.get("seqlen", 0)) != 4096:
        raise SystemExit("source calibration must be exactly 320 x 4096")
    from transformers import AutoTokenizer

    calibration_tokenizer = AutoTokenizer.from_pretrained(
        args.model, trust_remote_code=args.trust_remote_code
    )
    pad_token_id = getattr(calibration_tokenizer, "pad_token_id", None)
    if pad_token_id is None:
        # These manifest windows are tokenized at fixed length without padding.
        # Tokenizers such as Llama 3.1 intentionally define no pad token, so a
        # missing pad ID is not an error and no pad IDs can occur in the data.
        pad_occurrences = 0
        pad_validation = "not_applicable_tokenizer_defines_no_pad_token_fixed_length_windows"
    else:
        pad_occurrences = sum(
            token == int(pad_token_id)
            for window in windows
            for token in window
        )
        pad_validation = "tokenizer_pad_id_absent_from_fixed_length_windows"
    if pad_occurrences:
        raise SystemExit(
            "fixed-length source windows contain tokenizer pad IDs; refusing to drop their mask: "
            f"pad_token_id={pad_token_id} occurrences={pad_occurrences}"
        )
    dataset = TokenWindowDataset(windows)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, drop_last=False)

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    args.output_dir.mkdir(parents=True)
    config = {
        "purpose": "full AutoRound W3A16/G128 anchor under frozen RedPajama protocol",
        "model": args.model,
        "anchor_method": "AutoRound",
        "bits": args.bits,
        "group_size": args.group_size,
        "sym": True,
        "manifest": str(args.manifest.resolve()),
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "dataset": role["dataset"],
        "seqlen": 4096,
        "nsamples": 320,
        "iters": args.iters,
        "batch_size": args.batch_size,
        "calibration_pad_token_id": int(pad_token_id) if pad_token_id is not None else None,
        "calibration_pad_token_occurrences": pad_occurrences,
        "calibration_pad_validation": pad_validation,
        "attention_mask_dtype": "input_ids-only fixed-length windows; no dataset padding mask",
        "attention_mask_policy": (
            "Qwen3.5 text-only mode validates and drops AutoRound's synthetic terminal-token sentinel mask"
            if args.force_llm_mode
            else "fixed-length unpadded causal windows; dataset omits a padding mask and AutoRound uses the model architecture's standard causal attention handling"
        ),
        "seed": args.seed,
        "device_map": args.device_map,
        "low_gpu_mem_usage": args.low_gpu_mem_usage,
        "force_llm_mode": args.force_llm_mode,
        "format": args.format,
        "visible_gpus": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "run_timestamp": stamp,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "status": "running",
    }
    config_path = args.output_dir / f"run_config_{stamp}.json"
    config_path.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    started = time.perf_counter()
    try:
        from auto_round import AutoRound

        if args.force_llm_mode:
            import auto_round.autoround as autoround_module

            autoround_module.is_mllm_model = lambda *_, **__: False
            install_qwen35_unpadded_causal_mask_compatibility()

        autoround = AutoRound(
            args.model,
            scheme="W3A16",
            bits=3,
            group_size=128,
            sym=True,
            dataset=loader,
            seqlen=4096,
            nsamples=320,
            iters=args.iters,
            batch_size=args.batch_size,
            device_map=args.device_map,
            seed=args.seed,
            low_gpu_mem_usage=args.low_gpu_mem_usage,
            trust_remote_code=args.trust_remote_code,
        )
        _, folders = autoround.quantize_and_save(output_dir=str(args.output_dir / "checkpoint"), format=args.format)
        resolved = [str(path) for path in folders] if isinstance(folders, list) else [str(folders)]
        config.update(
            {
                "status": "complete",
                "output_folders": resolved,
                "elapsed_seconds": time.perf_counter() - started,
                "finished_at": datetime.now(timezone.utc).isoformat(),
            }
        )
    except BaseException as error:
        config.update(
            {
                "status": "failed",
                "error_type": type(error).__name__,
                "error": str(error),
                "elapsed_seconds": time.perf_counter() - started,
                "finished_at": datetime.now(timezone.utc).isoformat(),
            }
        )
        raise
    finally:
        config_path.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(config, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
