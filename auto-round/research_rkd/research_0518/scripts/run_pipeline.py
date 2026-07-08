#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
LEGACY_SCRIPT_DIR = WORKSPACE_ROOT / "research" / "research-20260403" / "scripts"
RESEARCH_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the output-distribution AutoRound research pipeline.")
    parser.add_argument("--model", required=True, help="Base FP model path.")
    parser.add_argument(
        "--bits",
        nargs="+",
        type=int,
        default=[4],
        help="Bit-widths to evaluate. Default: 4.",
    )
    parser.add_argument("--group-size", type=int, default=128, help="Weight group size.")
    parser.add_argument("--seqlen", type=int, default=512, help="AutoRound sequence length.")
    parser.add_argument("--nsamples", type=int, default=128, help="AutoRound sample count.")
    parser.add_argument("--iters", type=int, default=200, help="AutoRound optimization iterations.")
    parser.add_argument("--batch-size", type=int, default=8, help="AutoRound batch size.")
    parser.add_argument(
        "--device",
        default="cuda:0",
        help="Visible device for evaluation and plotting, typically cuda:0 when CUDA_VISIBLE_DEVICES is set.",
    )
    parser.add_argument("--quant-device-map", default="0", help="Device map passed into AutoRound.")
    parser.add_argument(
        "--dtype",
        default="bfloat16",
        choices=["float16", "bfloat16", "float32"],
        help="Model loading dtype for evaluation and plots.",
    )
    parser.add_argument(
        "--full-eval-tasks",
        default="boolq,piqa,hellaswag,arc_challenge,winogrande,mathqa",
        help="Comma-separated lm-eval tasks used as the representative full-set evaluation suite.",
    )
    parser.add_argument(
        "--prompts-file",
        default=str(RESEARCH_ROOT / "data" / "probe_prompts.json"),
        help="Probe prompts JSON file.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Temperature for the overlap objective and plotting.",
    )
    parser.add_argument(
        "--topk",
        type=int,
        default=256,
        help="Top-k FP ranks used for the overlap objective and plots.",
    )
    parser.add_argument(
        "--num-positions",
        type=int,
        default=32,
        help="Number of token positions sampled per batch in the overlap objective.",
    )
    parser.add_argument(
        "--dist-overlap-block-weights-file",
        default=None,
        help="Optional JSON file mapping block names to weights for the dist_overlap objective.",
    )
    parser.add_argument(
        "--dist-overlap-mse-regularization",
        type=float,
        default=0.0,
        help="Optional hidden-state MSE anchor added to the dist_overlap objective.",
    )
    parser.add_argument(
        "--transformers-src",
        default=None,
        help="Optional local transformers source checkout used for compatibility.",
    )
    parser.add_argument("--trust-remote-code", action="store_true", help="Enable trust_remote_code.")
    parser.add_argument("--skip-existing", action="store_true", help="Skip steps whose expected outputs already exist.")
    parser.add_argument("--skip-quant", action="store_true", help="Skip quantization and reuse existing model dirs.")
    parser.add_argument("--skip-eval", action="store_true", help="Skip benchmark evaluation.")
    parser.add_argument("--skip-plots", action="store_true", help="Skip overlap plotting.")
    parser.add_argument("--skip-report", action="store_true", help="Skip report generation.")
    return parser.parse_args()


def command_with_optional_flag(command: list[str], flag: str, value: str | None) -> list[str]:
    if value:
        command.extend([flag, value])
    return command


def run_command(command: list[str], cwd: Path) -> None:
    print(" ".join(command), flush=True)
    subprocess.run(command, cwd=str(cwd), check=True)


def maybe_run(command: list[str], cwd: Path, expected_output: Path | None, skip_existing: bool) -> None:
    if skip_existing and expected_output is not None and expected_output.exists():
        print(f"skip existing -> {expected_output}", flush=True)
        return
    run_command(command, cwd)


def main() -> None:
    args = parse_args()
    results_root = RESEARCH_ROOT / "results"
    figures_root = RESEARCH_ROOT / "figures"
    results_root.mkdir(parents=True, exist_ok=True)
    figures_root.mkdir(parents=True, exist_ok=True)

    quant_script = RESEARCH_ROOT / "scripts" / "quantize_with_objective.py"
    plot_script = RESEARCH_ROOT / "scripts" / "plot_output_distributions.py"
    report_script = RESEARCH_ROOT / "scripts" / "summarize_results.py"
    eval_script = RESEARCH_ROOT / "scripts" / "evaluate_full_tasks.py"
    fp_eval_file = results_root / "fp_full_eval.json"

    manifests: list[str] = []
    for bit in args.bits:
        bit_root = results_root / f"bit{bit}"
        model_root = bit_root / "models"
        model_root.mkdir(parents=True, exist_ok=True)
        mse_model_dir = model_root / "mse"
        overlap_model_dir = model_root / "dist_overlap"
        eval_file = bit_root / "eval.json"
        overlap_summary_file = bit_root / "overlap_summary.json"
        figure_dir = figures_root / f"bit{bit}"
        figure_dir.mkdir(parents=True, exist_ok=True)
        manifest_file = bit_root / "run_manifest.json"
        manifests.append(str(manifest_file))

        if not args.skip_quant:
            common_quant_args = [
                sys.executable,
                str(quant_script),
                "--model",
                args.model,
                "--bits",
                str(bit),
                "--group-size",
                str(args.group_size),
                "--seqlen",
                str(args.seqlen),
                "--nsamples",
                str(args.nsamples),
                "--iters",
                str(args.iters),
                "--batch-size",
                str(args.batch_size),
                "--device-map",
                args.quant_device_map,
                "--output-distribution-temperature",
                str(args.temperature),
                "--output-distribution-topk",
                str(args.topk),
                "--output-distribution-num-positions",
                str(args.num_positions),
            ]
            if args.trust_remote_code:
                common_quant_args.append("--trust-remote-code")
            command_with_optional_flag(common_quant_args, "--transformers-src", args.transformers_src)

            mse_command = common_quant_args + [
                "--output-dir",
                str(mse_model_dir),
                "--objective",
                "mse",
            ]
            overlap_command = common_quant_args + [
                "--output-dir",
                str(overlap_model_dir),
                "--objective",
                "dist_overlap",
                "--output-distribution-mse-regularization",
                str(args.dist_overlap_mse_regularization),
            ]
            command_with_optional_flag(
                overlap_command,
                "--output-distribution-block-weights-file",
                args.dist_overlap_block_weights_file,
            )

            maybe_run(mse_command, WORKSPACE_ROOT, mse_model_dir / "config.json", args.skip_existing)
            maybe_run(overlap_command, WORKSPACE_ROOT, overlap_model_dir / "config.json", args.skip_existing)

        if not args.skip_eval:
            fp_eval_command = [
                sys.executable,
                str(eval_script),
                "--out-file",
                str(fp_eval_file),
                "--device",
                args.device,
                "--dtype",
                args.dtype,
                "--tasks",
                args.full_eval_tasks,
                "--batch-size",
                "8",
                "--max-batch-size",
                "16",
                "--model-spec",
                f"fp={args.model}",
            ]
            if args.trust_remote_code:
                fp_eval_command.append("--trust-remote-code")
            command_with_optional_flag(fp_eval_command, "--transformers-src", args.transformers_src)
            maybe_run(fp_eval_command, WORKSPACE_ROOT, fp_eval_file, args.skip_existing)

            eval_command = [
                sys.executable,
                str(eval_script),
                "--out-file",
                str(eval_file),
                "--device",
                args.device,
                "--dtype",
                args.dtype,
                "--tasks",
                args.full_eval_tasks,
                "--batch-size",
                "8",
                "--max-batch-size",
                "16",
                "--reuse-fp-results-file",
                str(fp_eval_file),
                "--model-spec",
                f"w{bit}_mse={mse_model_dir}",
                "--model-spec",
                f"w{bit}_dist_overlap={overlap_model_dir}",
            ]
            if args.trust_remote_code:
                eval_command.append("--trust-remote-code")
            command_with_optional_flag(eval_command, "--transformers-src", args.transformers_src)
            maybe_run(eval_command, WORKSPACE_ROOT, eval_file, args.skip_existing)

        if not args.skip_plots:
            plot_command = [
                sys.executable,
                str(plot_script),
                "--reference-model",
                f"fp={args.model}",
                "--compare-model",
                f"w{bit}_mse={mse_model_dir}",
                "--compare-model",
                f"w{bit}_dist_overlap={overlap_model_dir}",
                "--prompts-file",
                args.prompts_file,
                "--out-dir",
                str(figure_dir),
                "--summary-file",
                str(overlap_summary_file),
                "--device",
                args.device,
                "--dtype",
                args.dtype,
                "--temperature",
                str(args.temperature),
                "--topk",
                str(args.topk),
            ]
            if args.trust_remote_code:
                plot_command.append("--trust-remote-code")
            command_with_optional_flag(plot_command, "--transformers-src", args.transformers_src)
            maybe_run(plot_command, WORKSPACE_ROOT, overlap_summary_file, args.skip_existing)

        manifest_payload = {
            "bit": bit,
            "model": args.model,
            "mse_model_dir": str(mse_model_dir),
            "dist_overlap_model_dir": str(overlap_model_dir),
            "fp_eval_file": str(fp_eval_file),
            "eval_file": str(eval_file),
            "overlap_file": str(overlap_summary_file),
            "figure_dir": str(figure_dir),
            "full_eval_tasks": [task.strip() for task in args.full_eval_tasks.split(",") if task.strip()],
            "prompts_file": str(Path(args.prompts_file).resolve()),
            "seqlen": args.seqlen,
            "nsamples": args.nsamples,
            "iters": args.iters,
            "batch_size": args.batch_size,
            "group_size": args.group_size,
            "temperature": args.temperature,
            "topk": args.topk,
            "num_positions": args.num_positions,
            "dist_overlap_block_weights_file": (
                str(Path(args.dist_overlap_block_weights_file).resolve())
                if args.dist_overlap_block_weights_file
                else None
            ),
            "dist_overlap_mse_regularization": args.dist_overlap_mse_regularization,
            "device": args.device,
            "quant_device_map": args.quant_device_map,
            "dtype": args.dtype,
        }
        manifest_file.write_text(json.dumps(manifest_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if not args.skip_report:
        report_command = [
            sys.executable,
            str(report_script),
            "--research-root",
            str(RESEARCH_ROOT),
            "--report-file",
            str(RESEARCH_ROOT / "REPORT.md"),
        ]
        maybe_run(report_command, WORKSPACE_ROOT, RESEARCH_ROOT / "REPORT.md", args.skip_existing)


if __name__ == "__main__":
    main()