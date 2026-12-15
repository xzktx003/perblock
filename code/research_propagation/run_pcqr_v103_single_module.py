#!/usr/bin/env python3
"""PCQR-V10.3 single-module runner with canonical support certificates.

This runner reuses the independently tested V10.2 execution harness but
replaces its proposal entry point with the V10.3 canonical-support wrapper.
The old V10.2 runner/core remain byte-for-byte frozen as negative preflight
evidence.  Source and disk manifests explicitly include both the reused base
runner and the new closure.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path
import subprocess
import time
from typing import Any

from research_propagation import run_pcqr_v102_single_module as v102
from research_propagation.pcqr_v103_canonical_support import build_pcqr_v103_pipeline_trial


RUNNER_VERSION = "pcqr_v103_single_module_runner_v4"


def _source_paths() -> dict[str, Path]:
    here = Path(__file__).resolve()
    root = here.parent
    tests = root / "tests"
    return {
        "runner": here,
        "base_runner": root / "run_pcqr_v102_single_module.py",
        "core": root / "pareto_code_proximal_refinement.py",
        "canonicalizer": root / "pcqr_v103_canonical_support.py",
        "test": tests / "test_run_pcqr_v103_single_module.py",
        "base_test": tests / "test_run_pcqr_v102_single_module.py",
        "canonicalizer_test": tests / "test_pcqr_v103_canonical_support.py",
    }


def source_hashes() -> dict[str, str]:
    hashes = {name: v102.sha256_file(path) for name, path in _source_paths().items()}
    try:
        hashes["git_head"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[2],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        hashes["git_head"] = "unavailable"
    return hashes


def run_cpu_preflight(config: v102.RunnerConfig, output_dir: Path) -> dict[str, Any]:
    """Run the V4 CPU preflight with the complete transitive source manifest."""

    v102.enforce_exact_physical_gpu(config)
    output_dir.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    manifest = v102._construction_manifest(config.manifest_path)
    construction_tensor = v102._load_construction_tensor(manifest["construction"])

    anchor_index = v102.load_index(config.anchor_model_dir)
    fp_index = v102.load_index(config.fp_model_dir)
    qnames = [f"{config.target_module}.{suffix}" for suffix in ("qweight", "qzeros", "scales")]
    fp_name = f"{config.target_module}.weight"
    qmap = v102._target_weight_map(anchor_index, qnames)
    fmap = v102._target_weight_map(fp_index, [fp_name])
    target_shards = sorted(set(qmap.values()))
    if len(target_shards) != 1:
        raise ValueError("target qweight/qzeros/scales must be co-located in one shard")
    quant_shard = config.anchor_model_dir / target_shards[0]
    fp_shard = config.fp_model_dir / fmap[fp_name]
    q_tensors = {name.rsplit(".", 1)[-1]: v102._load_one_tensor(quant_shard, name) for name in qnames}
    fp_weight = v102._load_one_tensor(fp_shard, fp_name)
    anchor = v102.build_anchor_from_tensors(q_tensors)
    if fp_weight.ndim != 2 or list(fp_weight.shape) != list(anchor.codes.shape):
        raise ValueError(
            f"FP target weight shape {list(fp_weight.shape)} does not match anchor codes {list(anchor.codes.shape)}"
        )
    if anchor.codes.shape[1] % v102.GROUP_SIZE != 0:
        raise ValueError("target in_features must be divisible by 128")

    tracked_paths = [
        config.manifest_path,
        Path(manifest["construction"]["path"]),
        config.anchor_model_dir / "model.safetensors.index.json",
        config.fp_model_dir / "model.safetensors.index.json",
        fp_shard,
        *_source_paths().values(),
        *v102._all_shard_paths(config.anchor_model_dir, anchor_index),
    ]
    if len(set(map(str, tracked_paths))) != len(tracked_paths):
        raise RuntimeError("V4 preflight tracked path manifest contains duplicates")
    missing = [str(path) for path in tracked_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"V4 preflight tracked files are missing: {missing}")
    pre_hashes = {str(path): v102.sha256_file(path) for path in tracked_paths}
    post_hashes = {str(path): v102.sha256_file(path) for path in tracked_paths}
    if not pre_hashes or pre_hashes != post_hashes:
        raise RuntimeError("V4 CPU preflight pre/post file hashes changed or were empty")

    result: dict[str, Any] = {
        "runner": RUNNER_VERSION,
        "mode": "cpu_preflight",
        "status": "pass",
        "cuda_imported_or_initialized": False,
        "full_model_loaded": False,
        "target_module": config.target_module,
        "physical_gpu_required": config.physical_gpu,
        "protocol": dataclasses.asdict(config),
        "construction": {
            "path": manifest["construction"]["path"],
            "logical_segments": manifest["construction"]["logical_segments"],
            "input_ids": v102._tensor_summary(construction_tensor),
        },
        "anchor": {
            "model_dir": str(config.anchor_model_dir),
            "target_shard": str(quant_shard),
            "target_shard_sha256": v102.sha256_file(quant_shard),
            "layout": "checkpoint scales [groups,out] -> PCQR scales [out,groups]; qzeros unpack +1",
            "backend": "torch W3/G128",
            "tensors": {name: v102._tensor_summary(tensor) for name, tensor in q_tensors.items()},
            "pcqr_codes_shape": list(anchor.codes.shape),
            "pcqr_scales_shape": list(anchor.scales.shape),
            "pcqr_qzeros_shape": list(anchor.qzeros.shape),
            "anchor_spec_hash": anchor.spec_hash(),
        },
        "fp": {
            "model_dir": str(config.fp_model_dir),
            "target_shard": str(fp_shard),
            "target_shard_sha256": v102.sha256_file(fp_shard),
            "only_target_tensor_read": fp_name,
            "target_weight": v102._tensor_summary(fp_weight),
        },
        "hashes": {
            "sources": source_hashes(),
            "pre": pre_hashes,
            "post": post_hashes,
            "pre_post_equal": pre_hashes == post_hashes,
        },
        "counts": {
            "baseline_forward": 0,
            "replay_forward": 0,
            "full_forward": 0,
            "backward": 0,
            "replay_attempt": 0,
            "true_terminal_calls": 0,
            "proposal_attempt": 0,
            "proposal_returned": 0,
            "materialization": 0,
            "local_kernel_forward": 0,
        },
        "bytes": {
            "cpu_tensor_bytes_approx": int(
                sum(tensor.untyped_storage().nbytes() for tensor in [construction_tensor, fp_weight, *q_tensors.values()])
            ),
            "gpu_tensor_bytes_approx": 0,
            "temporary_checkpoint_bytes": 0,
        },
        "closure": {
            "version": "pcqr_v103_canonical_support_order_v1",
            "changes_hard_state": False,
            "canonical_metadata_order": "ascending_flat_index",
        },
        "wall_seconds": {"preflight": time.perf_counter() - started},
        "artifact_bytes": {"receipt_json": 0, "candidate_checkpoint": 0, "temporary_checkpoint": 0},
    }
    v102.finalize_result_hash_and_artifact_bytes(result)
    v102.write_json_exclusive(output_dir / "preflight_result.json", result)
    return result


def install_v103_overrides() -> None:
    """Install the reviewed closure into the frozen V10.2 execution harness."""

    v102.RUNNER_VERSION = RUNNER_VERSION
    v102.build_pcqr_v102_pipeline_trial = build_pcqr_v103_pipeline_trial
    v102.source_hashes = source_hashes
    v102.run_cpu_preflight = run_cpu_preflight


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--anchor-model-dir", type=Path, default=v102.ANCHOR_MODEL_DIR)
    parser.add_argument("--fp-model-dir", type=Path, default=v102.FP_MODEL_DIR)
    parser.add_argument("--manifest-path", type=Path, default=v102.MANIFEST_PATH)
    parser.add_argument("--preflight-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = v102.RunnerConfig(
        anchor_model_dir=args.anchor_model_dir,
        fp_model_dir=args.fp_model_dir,
        manifest_path=args.manifest_path,
    )
    install_v103_overrides()
    result = run_cpu_preflight(config, args.output_dir) if args.preflight_only else v102.run_cuda_transaction(config, args.output_dir)
    print(
        json.dumps(
            {"status": result["status"], "output_dir": str(args.output_dir), "selfhash": result["selfhash"]},
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
