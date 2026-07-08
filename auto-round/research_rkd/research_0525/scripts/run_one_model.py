#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
RESEARCH_ROOT = Path(__file__).resolve().parents[1]
REF_ROOT = WORKSPACE_ROOT / "research_rkd" / "research_0519"
SOURCE_ROOT_0518 = WORKSPACE_ROOT / "research_rkd" / "research_0518"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one model queue for the 2026-05-25 tau/loss experiment.")
    parser.add_argument("--model-id", required=True, help="Short model id, e.g. qwen3_8b.")
    parser.add_argument("--model", required=True, help="Base FP model path.")
    parser.add_argument("--config", default=str(RESEARCH_ROOT / "EXPERIMENT_CONFIG.json"))
    parser.add_argument("--python", default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--quant-device-map", default="0")
    parser.add_argument("--dtype", default="bfloat16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--objectives", nargs="+", default=None, help="Objective keys from config to run.")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--transformers-src", default=None)
    parser.add_argument("--low-gpu-mem-usage", action="store_true")
    parser.add_argument("--force-llm-mode", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--skip-plots", action="store_true")
    parser.add_argument("--skip-tau-sensitivity", action="store_true")
    return parser.parse_args()


def load_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def command_with_optional_flag(command: list[str], flag: str, value: str | None) -> None:
    if value:
        command.extend([flag, value])


def maybe_run(command: list[str], expected_output: Path | None, skip_existing: bool) -> None:
    if skip_existing and expected_output is not None and expected_output.exists():
        print(f"skip existing -> {expected_output}", flush=True)
        return
    print(" ".join(command), flush=True)
    subprocess.run(command, cwd=str(WORKSPACE_ROOT), check=True)


def resolve_transformers_src(args: argparse.Namespace, model: str) -> str | None:
    if args.transformers_src:
        return args.transformers_src
    for candidate in (
        WORKSPACE_ROOT / "research" / "research-20260406" / "third_party" / "transformers_main",
        WORKSPACE_ROOT / "research" / "research-20260403" / "third_party" / "transformers_main",
    ):
        if candidate.exists():
            return str(candidate)
    return None


def add_common_quant_args(command: list[str], config: dict[str, Any], args: argparse.Namespace, bit: int) -> None:
    quant = config["quantization"]
    shared = config["shared"]
    command.extend(
        [
            "--model",
            args.model,
            "--dataset",
            quant["dataset"],
            "--bits",
            str(bit),
            "--group-size",
            str(quant["group_size"]),
            "--seqlen",
            str(quant["seqlen"]),
            "--nsamples",
            str(quant["nsamples"]),
            "--iters",
            str(quant["iters"]),
            "--batch-size",
            str(quant["batch_size"]),
            "--device-map",
            args.quant_device_map,
            "--output-distribution-topk",
            str(shared["topk"]),
            "--output-distribution-num-positions",
            str(shared["num_positions"]),
        ]
    )
    if args.trust_remote_code:
        command.append("--trust-remote-code")
    if args.low_gpu_mem_usage:
        command.append("--low-gpu-mem-usage")
    if args.force_llm_mode:
        command.append("--force-llm-mode")
    command_with_optional_flag(command, "--transformers-src", resolve_transformers_src(args, args.model))


def add_overlap_args(command: list[str], objective: dict[str, Any], shared: dict[str, Any]) -> None:
    command.extend(
        [
            "--objective",
            "dist_overlap",
            "--output-distribution-temperature",
            str(objective["temperature"]),
            "--output-distribution-head-focus-regularization",
            str(objective.get("head_focus_regularization", 0.0)),
            "--output-distribution-head-focus-topk",
            str(shared["head_focus_topk"]),
            "--output-distribution-head-focus-temperature",
            str(objective.get("head_focus_temperature", objective["temperature"])),
            "--output-distribution-abnormal-peak-regularization",
            str(objective.get("abnormal_peak_regularization", 0.0)),
            "--output-distribution-abnormal-peak-topk",
            str(shared["abnormal_peak_topk"]),
            "--output-distribution-abnormal-peak-temperature",
            str(objective.get("abnormal_peak_temperature", objective["temperature"])),
        ]
    )
    secondary = float(objective.get("secondary_temperature", 0.0))
    if secondary > 0:
        command.extend(
            [
                "--output-distribution-secondary-temperature",
                str(secondary),
                "--output-distribution-dual-tau-weight",
                str(objective.get("dual_tau_weight", 0.55)),
            ]
        )
    if objective.get("rank_weighted_overlap"):
        command.append("--output-distribution-rank-weighted-overlap")


def objective_model_dir_name(objective_key: str, objective: dict[str, Any]) -> str:
    if objective.get("model_dir_name"):
        return objective["model_dir_name"]
    return objective_key


def reuse_from_reference(
    model_id: str,
    bit: int,
    objective_key: str,
    objective: dict[str, Any],
    target_dir: Path,
) -> bool:
    if not objective.get("reuse_from_0519"):
        return False
    source_dir = (
        REF_ROOT
        / "results"
        / model_id
        / f"bit{bit}"
        / "models"
        / objective_model_dir_name(objective_key, objective)
    )
    if not (source_dir / "config.json").exists():
        print(f"reference model missing: {source_dir}", flush=True)
        return False
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    if target_dir.exists():
        if (target_dir / "config.json").exists():
            print(f"reuse already present -> {target_dir}", flush=True)
            return True
        shutil.rmtree(target_dir)
    print(f"link reference model {source_dir} -> {target_dir}", flush=True)
    os.symlink(source_dir.resolve(), target_dir, target_is_directory=True)
    return True


def maybe_evaluate_fp(args: argparse.Namespace, config: dict[str, Any], fp_eval_file: Path) -> None:
    if args.skip_eval:
        return
    ref_fp = REF_ROOT / "results" / args.model_id / "fp_eval.json"
    if ref_fp.exists() and not fp_eval_file.exists():
        fp_eval_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ref_fp, fp_eval_file)
        print(f"copied fp eval from reference -> {fp_eval_file}", flush=True)
        return
    eval_script = SOURCE_ROOT_0518 / "scripts" / "evaluate_full_tasks.py"
    command = [
        args.python,
        str(eval_script),
        "--out-file",
        str(fp_eval_file),
        "--tasks",
        ",".join(config["tasks"]),
        "--device",
        args.device,
        "--dtype",
        args.dtype,
        "--batch-size",
        "8",
        "--max-batch-size",
        "16",
        "--model-spec",
        f"fp={args.model}",
    ]
    if args.trust_remote_code:
        command.append("--trust-remote-code")
    command_with_optional_flag(command, "--transformers-src", resolve_transformers_src(args, args.model))
    maybe_run(command, fp_eval_file, args.skip_existing)


def ensure_block_weights(
    args: argparse.Namespace,
    config: dict[str, Any],
    bit: int,
    bit_root: Path,
    figure_root: Path,
    prompts_file: Path,
) -> Path:
    blockwise_summary = bit_root / "blockwise_overlap_summary.json"
    blockwise_figure = figure_root / "blockwise_overlap_weights.png"
    block_weights_file = bit_root / "blockwise_overlap_weights.json"
    mse_model_dir = bit_root / "models" / "mse"
    if not (mse_model_dir / "config.json").exists():
        raise FileNotFoundError(f"MSE baseline missing: {mse_model_dir}")

    analyze_script = SOURCE_ROOT_0518 / "scripts" / "analyze_blockwise_overlap.py"
    shared = config["shared"]
    command = [
        args.python,
        str(analyze_script),
        "--reference-model",
        f"fp={args.model}",
        "--compare-model",
        f"w{bit}_mse={mse_model_dir}",
        "--prompts-file",
        str(prompts_file),
        "--summary-file",
        str(blockwise_summary),
        "--figure-file",
        str(blockwise_figure),
        "--weights-file",
        str(block_weights_file),
        "--weight-source-model",
        f"w{bit}_mse",
        "--device",
        args.device,
        "--dtype",
        args.dtype,
        "--temperature",
        str(config["metric_temperature"]),
        "--topk",
        str(config["metric_topk"]),
        "--num-positions",
        str(shared["num_positions"]),
        "--min-weight",
        str(shared["block_weight_min"]),
        "--max-weight",
        str(shared["block_weight_max"]),
    ]
    if args.trust_remote_code:
        command.append("--trust-remote-code")
    command_with_optional_flag(command, "--transformers-src", resolve_transformers_src(args, args.model))
    maybe_run(command, block_weights_file, args.skip_existing)
    return block_weights_file


def train_objective(
    args: argparse.Namespace,
    config: dict[str, Any],
    bit: int,
    objective_key: str,
    objective: dict[str, Any],
    model_dir: Path,
    block_weights_file: Path,
) -> None:
    if objective.get("objective") == "mse" or objective.get("reuse_from_0519"):
        if reuse_from_reference(args.model_id, bit, objective_key, objective, model_dir):
            return
    quant_script = SOURCE_ROOT_0518 / "scripts" / "quantize_with_objective.py"
    shared = config["shared"]
    if objective.get("objective") == "mse":
        command = [args.python, str(quant_script), "--output-dir", str(model_dir), "--objective", "mse"]
        add_common_quant_args(command, config, args, bit)
        maybe_run(command, model_dir / "config.json", args.skip_existing)
        return

    command = [
        args.python,
        str(quant_script),
        "--output-dir",
        str(model_dir),
        "--output-distribution-block-weights-file",
        str(block_weights_file),
    ]
    add_overlap_args(command, objective, shared)
    add_common_quant_args(command, config, args, bit)
    maybe_run(command, model_dir / "config.json", args.skip_existing)


def plot_objectives(
    args: argparse.Namespace,
    config: dict[str, Any],
    bit: int,
    objective_keys: list[str],
    model_dirs: dict[str, Path],
    figure_root: Path,
    overlap_summary_file: Path,
    prompts_file: Path,
) -> None:
    plot_script = SOURCE_ROOT_0518 / "scripts" / "plot_output_distributions.py"
    shared = config["shared"]
    command = [
        args.python,
        str(plot_script),
        "--reference-model",
        f"fp={args.model}",
        "--prompts-file",
        str(prompts_file),
        "--out-dir",
        str(figure_root),
        "--summary-file",
        str(overlap_summary_file),
        "--device",
        args.device,
        "--dtype",
        args.dtype,
        "--temperature",
        str(config["metric_temperature"]),
        "--topk",
        str(config["metric_topk"]),
        "--plot-topk",
        str(shared["plot_topk"]),
        "--display-head-topk",
        str(shared["display_head_topk"]),
        "--display-temperature",
        str(config["metric_display_temperature"]),
    ]
    for key in objective_keys:
        if key == "mse":
            command.extend(["--compare-model", f"w{bit}_mse={model_dirs[key]}"])
        else:
            command.extend(["--compare-model", f"w{bit}_{key}={model_dirs[key]}"])
    if args.trust_remote_code:
        command.append("--trust-remote-code")
    command_with_optional_flag(command, "--transformers-src", resolve_transformers_src(args, args.model))
    maybe_run(command, overlap_summary_file, args.skip_existing)


def evaluate_objectives(
    args: argparse.Namespace,
    config: dict[str, Any],
    bit: int,
    objective_keys: list[str],
    model_dirs: dict[str, Path],
    fp_eval_file: Path,
    eval_file: Path,
) -> None:
    eval_script = SOURCE_ROOT_0518 / "scripts" / "evaluate_full_tasks.py"
    command = [
        args.python,
        str(eval_script),
        "--out-file",
        str(eval_file),
        "--reuse-fp-results-file",
        str(fp_eval_file),
        "--tasks",
        ",".join(config["tasks"]),
        "--device",
        args.device,
        "--dtype",
        args.dtype,
        "--batch-size",
        "8",
        "--max-batch-size",
        "16",
    ]
    for key in objective_keys:
        if key == "mse":
            command.extend(["--model-spec", f"w{bit}_mse={model_dirs[key]}"])
        else:
            command.extend(["--model-spec", f"w{bit}_{key}={model_dirs[key]}"])
    if args.trust_remote_code:
        command.append("--trust-remote-code")
    command_with_optional_flag(command, "--transformers-src", resolve_transformers_src(args, args.model))
    maybe_run(command, eval_file, args.skip_existing)


def run_tau_sensitivity(
    args: argparse.Namespace,
    config: dict[str, Any],
    bit: int,
    objective_keys: list[str],
    model_dirs: dict[str, Path],
    prompts_file: Path,
    out_file: Path,
) -> None:
    if args.skip_tau_sensitivity:
        return
    script = RESEARCH_ROOT / "scripts" / "analyze_tau_sensitivity.py"
    command = [
        args.python,
        str(script),
        "--reference-model",
        f"fp={args.model}",
        "--prompts-file",
        str(prompts_file),
        "--out-file",
        str(out_file),
        "--figure-file",
        str(out_file.with_suffix(".png")),
        "--device",
        args.device,
        "--dtype",
        args.dtype,
        "--topk",
        str(config["metric_topk"]),
        "--temperatures",
        ",".join(str(t) for t in config["tau_sensitivity_grid"]),
    ]
    for key in objective_keys:
        if key == "mse":
            command.extend(["--compare-model", f"w{bit}_mse={model_dirs[key]}"])
        else:
            command.extend(["--compare-model", f"w{bit}_{key}={model_dirs[key]}"])
    if args.trust_remote_code:
        command.append("--trust-remote-code")
    command_with_optional_flag(command, "--transformers-src", resolve_transformers_src(args, args.model))
    maybe_run(command, out_file, args.skip_existing)


def run_model(args: argparse.Namespace, config: dict[str, Any]) -> None:
    bits = [int(bit) for bit in config["bits"]]
    objective_keys = args.objectives or [key for key in config["objectives"] if key != "mse"]
    objective_keys = ["mse"] + [key for key in objective_keys if key != "mse"]
    prompts_file = RESEARCH_ROOT / "data" / "probe_prompts.json"

    model_root = RESEARCH_ROOT / "results" / args.model_id
    model_root.mkdir(parents=True, exist_ok=True)
    fp_eval_file = model_root / "fp_eval.json"
    maybe_evaluate_fp(args, config, fp_eval_file)

    for bit in bits:
        bit_root = model_root / f"bit{bit}"
        figure_root = RESEARCH_ROOT / "figures" / args.model_id / f"bit{bit}"
        model_root_dir = bit_root / "models"
        model_root_dir.mkdir(parents=True, exist_ok=True)
        figure_root.mkdir(parents=True, exist_ok=True)

        model_dirs = {key: model_root_dir / objective_model_dir_name(key, config["objectives"][key]) for key in objective_keys}

        train_objective(args, config, bit, "mse", config["objectives"]["mse"], model_dirs["mse"], Path())
        block_weights_file = ensure_block_weights(args, config, bit, bit_root, figure_root, prompts_file)

        for key in objective_keys:
            if key == "mse":
                continue
            train_objective(
                args,
                config,
                bit,
                key,
                config["objectives"][key],
                model_dirs[key],
                block_weights_file,
            )

        overlap_summary_file = bit_root / "overlap_summary.json"
        eval_file = bit_root / "eval.json"
        tau_file = bit_root / "tau_sensitivity.json"

        if not args.skip_plots:
            plot_objectives(
                args,
                config,
                bit,
                objective_keys,
                model_dirs,
                figure_root,
                overlap_summary_file,
                prompts_file,
            )
            run_tau_sensitivity(
                args,
                config,
                bit,
                objective_keys,
                model_dirs,
                prompts_file,
                tau_file,
            )

        if not args.skip_eval:
            evaluate_objectives(args, config, bit, objective_keys, model_dirs, fp_eval_file, eval_file)

        manifest = {
            "model_id": args.model_id,
            "model": args.model,
            "bit": bit,
            "tasks": config["tasks"],
            "objective_keys": objective_keys,
            "model_dirs": {key: str(path) for key, path in model_dirs.items()},
            "fp_eval_file": str(fp_eval_file),
            "eval_file": str(eval_file),
            "overlap_summary_file": str(overlap_summary_file),
            "tau_sensitivity_file": str(tau_file),
            "figure_root": str(figure_root),
            "config_file": str(args.config),
        }
        (bit_root / "run_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )


def main() -> None:
    args = parse_args()
    config = load_json(args.config)
    if args.python is None:
        args.python = config["environment"]["python"]
    if not args.trust_remote_code:
        args.trust_remote_code = True
    if not args.force_llm_mode:
        args.force_llm_mode = True
    run_model(args, config)


if __name__ == "__main__":
    main()
