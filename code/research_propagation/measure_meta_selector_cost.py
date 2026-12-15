"""Measure the CPU-only cost of constructing the cross-model train selector.

This benchmark deliberately measures only the *selector preparation* path:
leave-one-model-out calibration-bank assembly, target-side meta ranking, and
fusion with the train-only base selector.  It never loads a model, performs
candidate reconstruction, reads quality metrics, or touches a held-out split.
The resulting ledger is kept under ``code/research_propagation/results`` so
that the online selector cost is not silently folded into the GPU runner cost.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"

MODEL_CONFIG = {
    "qwen3_8b": {
        "target_probe": RESULTS / "rauba_rc2a_signature2_qwen3_8b_20260926-1040" / "probe.json",
        "base_selector": RESULTS / "rauba_rc2a_ace_tcapsynth_qwen3_8b_20260928-1000" / "frozen" / "selector.json",
    },
    "qwen3_14b": {
        "target_probe": RESULTS / "rauba_rc2a_signature2_qwen3_14b_20260926-0135" / "probe.json",
        "base_selector": RESULTS / "rauba_rc2a_ace_tcapsynth_qwen3_14b_20260928-0140" / "frozen" / "selector.json",
    },
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run_stage(
    *,
    name: str,
    command: list[str],
    cwd: Path,
    log_dir: Path,
    env: dict[str, str],
) -> dict[str, Any]:
    stdout_path = log_dir / f"{name}.stdout.log"
    stderr_path = log_dir / f"{name}.stderr.log"
    started = time.perf_counter()
    wall_start = time.time()
    completed = subprocess.run(
        command,
        cwd=str(cwd),
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    elapsed = time.perf_counter() - started
    stdout_path.write_text(completed.stdout, encoding="utf-8")
    stderr_path.write_text(completed.stderr, encoding="utf-8")
    if completed.returncode != 0:
        raise RuntimeError(
            f"{name} failed with exit code {completed.returncode}; "
            f"see {stdout_path} and {stderr_path}"
        )
    return {
        "name": name,
        "command": command,
        "started_unix": wall_start,
        "wall_seconds": elapsed,
        "returncode": completed.returncode,
        "stdout_log": str(stdout_path.resolve()),
        "stderr_log": str(stderr_path.resolve()),
    }


def _assert_exists(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)


def _measure_model(model_id: str, root: Path, python: str) -> dict[str, Any]:
    config = MODEL_CONFIG[model_id]
    target_probe = Path(config["target_probe"])
    base_selector = Path(config["base_selector"])
    _assert_exists(target_probe)
    _assert_exists(base_selector)

    model_root = root / model_id
    model_root.mkdir(parents=True, exist_ok=False)
    log_dir = model_root / "logs"
    log_dir.mkdir()
    bank = model_root / "calibration_bank.json"
    meta = model_root / "fused_rank_selector.json"
    fused = model_root / "fused_train_selector_v2.json"
    env = dict(os.environ)
    # The scripts are intentionally CPU-only; make accidental GPU use visible.
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONHASHSEED"] = "0"
    env["TOKENIZERS_PARALLELISM"] = "false"

    stages: list[dict[str, Any]] = []
    stages.append(
        _run_stage(
            name="build_calibration_bank",
            command=[
                python,
                str(HERE / "build_qwen_meta_calibration_bank.py"),
                "--output",
                str(bank),
                "--exclude-model",
                model_id,
            ],
            cwd=HERE.parents[1],
            log_dir=log_dir,
            env=env,
        )
    )
    stages.append(
        _run_stage(
            name="select_meta_rank",
            command=[
                python,
                str(HERE / "select_meta_calibrated_fs_cba.py"),
                "--target-probe",
                str(target_probe),
                "--calibration-bank",
                str(bank),
                "--target-model-id",
                model_id,
                "--top-k",
                "4",
                "--ridge",
                "0.01",
                "--calibration-mode",
                "rank",
                "--base-selector",
                str(base_selector),
                "--meta-weight",
                "0.2",
                "--output",
                str(meta),
            ],
            cwd=HERE.parents[1],
            log_dir=log_dir,
            env=env,
        )
    )
    stages.append(
        _run_stage(
            name="compose_fused_train_selector",
            command=[
                python,
                str(HERE / "compose_fused_meta_train_selector.py"),
                "--base-selector",
                str(base_selector),
                "--meta-selector",
                str(meta),
                "--output",
                str(fused),
            ],
            cwd=HERE.parents[1],
            log_dir=log_dir,
            env=env,
        )
    )
    payload = json.loads(fused.read_text(encoding="utf-8"))
    total = sum(float(stage["wall_seconds"]) for stage in stages)
    return {
        "model_id": model_id,
        "stages": stages,
        "wall_seconds_sum": total,
        "outputs": {
            "calibration_bank": {
                "path": str(bank.resolve()),
                "sha256": _sha256(bank),
                "bytes": bank.stat().st_size,
            },
            "meta_selector": {
                "path": str(meta.resolve()),
                "sha256": _sha256(meta),
                "bytes": meta.stat().st_size,
            },
            "fused_train_selector": {
                "path": str(fused.resolve()),
                "sha256": _sha256(fused),
                "bytes": fused.stat().st_size,
            },
        },
        "ordered_acquisition_queue": payload["ordered_acquisition_queue"],
        "selection_split": payload["selection_split"],
        "heldout_or_test_read": payload["heldout_or_test_read"],
        "quality_metrics_read": payload["quality_metrics_read"],
        "candidate_checkpoint_written": payload["candidate_checkpoint_written"],
        "cost_scope": {
            "included": [
                "CPU calibration-bank assembly from existing train-only probes and labels",
                "CPU leave-one-model-out ridge/rank meta ranking",
                "CPU fusion with the existing train-only base selector",
            ],
            "excluded": [
                "generation of the raw signature probe",
                "generation of exact train labels used to build the offline bank",
                "model loading, candidate construction, fold scoring, and checkpoint materialization",
            ],
            "gpu_used": False,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--python", default=sys.executable)
    args = parser.parse_args()
    root = args.output_root.resolve()
    if root.exists():
        raise FileExistsError(root)
    root.mkdir(parents=True)
    started = time.perf_counter()
    models = [_measure_model(model_id, root, args.python) for model_id in MODEL_CONFIG]
    result = {
        "method": "RAUBA-meta-selector-preparation-cost-v1",
        "started_unix": time.time() - (time.perf_counter() - started),
        "python": args.python,
        "cuda_visible_devices": "",
        "models": models,
        "wall_seconds_sum_all_models": sum(float(item["wall_seconds_sum"]) for item in models),
        "cost_scope": {
            "online_selector_preparation": True,
            "model_inference": False,
            "quality_metrics_read": False,
            "heldout_or_test_read": False,
        },
    }
    (root / "result_summary.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
