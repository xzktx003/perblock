#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
RESEARCH_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Post-process the weighted+regularized hard-task round.")
    parser.add_argument(
        "--round-root",
        default=str(RESEARCH_ROOT / "weighted_reg_hard"),
        help="Path to the weighted_reg_hard round root.",
    )
    parser.add_argument("--bits", nargs="+", type=int, default=[2, 3, 4], help="Bit-widths to process.")
    parser.add_argument("--device", default="cuda:0", help="Visible device for evaluation and plotting.")
    parser.add_argument(
        "--dtype",
        default="bfloat16",
        choices=["float16", "bfloat16", "float32"],
        help="Model loading dtype for evaluation and plots.",
    )
    parser.add_argument("--trust-remote-code", action="store_true", help="Enable trust_remote_code.")
    parser.add_argument("--skip-existing", action="store_true", help="Skip files that already exist.")
    parser.add_argument(
        "--transformers-src",
        default=None,
        help="Optional local transformers source checkout used for compatibility.",
    )
    return parser.parse_args()


def load_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _output_tokens(expected_output: Path, cwd: Path) -> list[str]:
    tokens = [str(expected_output)]
    try:
        tokens.append(str(expected_output.relative_to(cwd)))
    except ValueError:
        pass
    return tokens


def find_inflight_process(command: list[str], expected_output: Path | None, cwd: Path) -> int | None:
    if expected_output is None:
        return None
    script_token = Path(command[1]).name if len(command) > 1 else Path(command[0]).name
    output_tokens = _output_tokens(expected_output, cwd)
    process_list = subprocess.run(
        ["ps", "-eo", "pid=,args="],
        capture_output=True,
        text=True,
        check=True,
    )
    for line in process_list.stdout.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        pid_text, _, args = stripped.partition(" ")
        if not pid_text.isdigit() or not args:
            continue
        pid = int(pid_text)
        if pid == os.getpid():
            continue
        if script_token not in args:
            continue
        if any(token in args for token in output_tokens):
            return pid
    return None


def maybe_run(command: list[str], cwd: Path, expected_output: Path | None, skip_existing: bool) -> None:
    if skip_existing and expected_output is not None and expected_output.exists():
        print(f"skip existing -> {expected_output}", flush=True)
        return
    if skip_existing and expected_output is not None:
        inflight_pid = find_inflight_process(command, expected_output, cwd)
        if inflight_pid is not None:
            print(f"wait in-progress -> {expected_output} (pid={inflight_pid})", flush=True)
            while inflight_pid is not None and not expected_output.exists():
                time.sleep(30)
                inflight_pid = find_inflight_process(command, expected_output, cwd)
            if expected_output.exists():
                print(f"skip existing -> {expected_output}", flush=True)
                return
    print(" ".join(command), flush=True)
    subprocess.run(command, cwd=str(cwd), check=True)


def add_optional_flag(command: list[str], flag: str, value: str | None) -> None:
    if value:
        command.extend([flag, value])


def main() -> None:
    args = parse_args()
    round_root = Path(args.round_root).resolve()
    config = load_json(round_root / "EXPERIMENT_CONFIG.json")
    tasks = ",".join(config["hard_tasks"])
    variant_cfg = config["weighted_regularized_variant"]
    visualization_cfg = config.get("visualization", {})
    fp_eval_file = round_root / "results" / "fp_full_eval.json"

    eval_script = RESEARCH_ROOT / "scripts" / "evaluate_full_tasks.py"
    plot_script = RESEARCH_ROOT / "scripts" / "plot_output_distributions.py"
    report_script = RESEARCH_ROOT / "scripts" / "summarize_weighted_reg_hard_round.py"
    prompts_file = RESEARCH_ROOT / "data" / "probe_prompts.json"
    base_model = config["base_model"]
    baseline_root = Path(config["comparison_models"]["baseline_mse_root"]).resolve()
    weighted_root = Path(config["comparison_models"]["weighted_regularized_root"]).resolve()

    fp_eval_command = [
        sys.executable,
        str(eval_script),
        "--out-file",
        str(fp_eval_file),
        "--tasks",
        tasks,
        "--device",
        args.device,
        "--dtype",
        args.dtype,
        "--batch-size",
        "8",
        "--max-batch-size",
        "16",
        "--model-spec",
        f"fp={base_model}",
    ]
    if args.trust_remote_code:
        fp_eval_command.append("--trust-remote-code")
    add_optional_flag(fp_eval_command, "--transformers-src", args.transformers_src)
    maybe_run(fp_eval_command, WORKSPACE_ROOT, fp_eval_file, args.skip_existing)

    for bit in args.bits:
        bit_dir = round_root / "results" / f"bit{bit}"
        figure_dir = round_root / "figures" / f"bit{bit}"
        figure_dir.mkdir(parents=True, exist_ok=True)
        eval_file = bit_dir / "eval.json"
        overlap_summary_file = bit_dir / "overlap_summary.json"

        mse_model_dir = baseline_root / f"bit{bit}" / "models" / "mse"
        overlap_model_dir = baseline_root / f"bit{bit}" / "models" / "dist_overlap"
        weighted_model_dir = weighted_root / f"bit{bit}" / "models" / variant_cfg["output_dir_name"]
        if not weighted_model_dir.exists():
            raise FileNotFoundError(f"weighted model directory does not exist: {weighted_model_dir}")

        eval_command = [
            sys.executable,
            str(eval_script),
            "--out-file",
            str(eval_file),
            "--reuse-fp-results-file",
            str(fp_eval_file),
            "--tasks",
            tasks,
            "--device",
            args.device,
            "--dtype",
            args.dtype,
            "--batch-size",
            "8",
            "--max-batch-size",
            "16",
            "--model-spec",
            f"w{bit}_mse={mse_model_dir}",
            "--model-spec",
            f"w{bit}_dist_overlap={overlap_model_dir}",
            "--model-spec",
            f"w{bit}_dist_overlap_weighted_reg={weighted_model_dir}",
        ]
        if args.trust_remote_code:
            eval_command.append("--trust-remote-code")
        add_optional_flag(eval_command, "--transformers-src", args.transformers_src)
        maybe_run(eval_command, WORKSPACE_ROOT, eval_file, args.skip_existing)

        plot_command = [
            sys.executable,
            str(plot_script),
            "--reference-model",
            f"fp={base_model}",
            "--compare-model",
            f"w{bit}_mse={mse_model_dir}",
            "--compare-model",
            f"w{bit}_dist_overlap={overlap_model_dir}",
            "--compare-model",
            f"w{bit}_dist_overlap_weighted_reg={weighted_model_dir}",
            "--prompts-file",
            str(prompts_file),
            "--out-dir",
            str(figure_dir),
            "--summary-file",
            str(overlap_summary_file),
            "--device",
            args.device,
            "--dtype",
            args.dtype,
            "--temperature",
            str(variant_cfg["temperature"]),
            "--topk",
            str(variant_cfg["topk"]),
        ]
        if visualization_cfg.get("plot_topk") is not None:
            plot_command.extend(["--plot-topk", str(visualization_cfg["plot_topk"])])
        if visualization_cfg.get("display_head_topk") is not None:
            plot_command.extend(["--display-head-topk", str(visualization_cfg["display_head_topk"])])
        if visualization_cfg.get("display_temperature") is not None:
            plot_command.extend(["--display-temperature", str(visualization_cfg["display_temperature"])])
        if args.trust_remote_code:
            plot_command.append("--trust-remote-code")
        add_optional_flag(plot_command, "--transformers-src", args.transformers_src)
        maybe_run(plot_command, WORKSPACE_ROOT, overlap_summary_file, args.skip_existing)

    report_command = [
        sys.executable,
        str(report_script),
        "--round-root",
        str(round_root),
        "--report-file",
        str(round_root / "REPORT.md"),
    ]
    maybe_run(report_command, WORKSPACE_ROOT, round_root / "REPORT.md", args.skip_existing)


if __name__ == "__main__":
    main()