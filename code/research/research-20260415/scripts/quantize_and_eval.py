#!/usr/bin/env python3
"""Quantize a model with a given calibration set and evaluate on benchmarks.

Usage:
    python quantize_and_eval.py \
        --model /path/to/model \
        --calib-path /path/to/calib.json \
        --calib-name gsg \
        --output-dir ../results \
        --device cuda:0 \
        --tasks arc_challenge,hellaswag,piqa,mmlu,winogrande,openbookqa \
        [--transformers-src /path/to/transformers]

Outputs:
    results/eval_{model_short}_{calib_name}.json
"""

import argparse
import itertools
import json
import os
import shutil
import sys
import time
from pathlib import Path


def patch_quantized_eval_config(model_dir: str) -> None:
    config_path = Path(model_dir) / "config.json"
    if not config_path.is_file():
        return

    with open(config_path) as f:
        config = json.load(f)

    if config.get("model_type") != "qwen3_5_text":
        return

    quant_config = config.get("quantization_config") or {}
    block_names = quant_config.get("block_name_to_quantize") or []
    if not any(name.startswith("model.language_model.layers") for name in block_names):
        return

    quant_config["block_name_to_quantize"] = ["model.layers"]
    config["quantization_config"] = quant_config

    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)
        f.write("\n")

    print("[Q&E] Patched qwen3_5_text quant config for eval: block_name_to_quantize -> model.layers")


def patch_lm_eval_in_memory_autocast() -> None:
    import transformers
    from lm_eval.models import huggingface as hf_mod
    import torch

    if getattr(hf_mod.HFLM, "_autoround_in_memory_autocast_patched", False):
        return

    def _model_call(self, inps, attn_mask=None, labels=None):
        with torch.no_grad():
            if attn_mask is not None or labels is not None:
                assert attn_mask is not None and labels is not None
                assert transformers.AutoModelForSeq2SeqLM == self.AUTO_MODEL_CLASS
                return self.model(input_ids=inps, attention_mask=attn_mask, labels=labels).logits

            assert self.AUTO_MODEL_CLASS in (
                transformers.AutoModelForCausalLM,
                transformers.AutoModelForVision2Seq,
            )
            return self.model(inps).logits

    hf_mod.HFLM._model_call = _model_call
    hf_mod.HFLM._autoround_in_memory_autocast_patched = True
    print("[Q&E] Patched lm-eval HFLM autocast for in-memory evaluation")


def summarize_model_devices(model) -> str:
    devices = []
    seen = set()
    for tensor in itertools.chain(model.parameters(), model.buffers()):
        device = str(tensor.device)
        if device not in seen:
            seen.add(device)
            devices.append(device)
        if len(devices) >= 8:
            break
    if not devices:
        return "no-params-or-buffers"
    return ", ".join(devices)


def main():
    parser = argparse.ArgumentParser(description="Quantize + Evaluate")
    parser.add_argument("--model", required=True, help="Model path")
    parser.add_argument("--calib-path", required=True, help="Calibration JSON path")
    parser.add_argument("--calib-name", required=True, help="Calibration set name (for output naming)")
    parser.add_argument("--output-dir", default="results", help="Results output directory")
    parser.add_argument("--device", default="cuda:0", help="GPU device")
    parser.add_argument("--tasks", default="arc_challenge,hellaswag,piqa,mmlu,winogrande,openbookqa",
                        help="Comma-separated eval tasks")
    parser.add_argument("--eval-bs", type=int, default=32, help="Eval batch size")
    parser.add_argument("--scheme", default="W4A16", help="Quantization scheme")
    parser.add_argument("--iters", type=int, default=200, help="Quantization iterations")
    parser.add_argument("--seqlen", type=int, default=512, help="Sequence length")
    parser.add_argument("--nsamples", type=int, default=128, help="Number of calibration samples")
    parser.add_argument("--batch-size", type=int, default=8, help="Quantization batch size")
    parser.add_argument("--group-size", type=int, default=128, help="Quantization group size")
    parser.add_argument("--transformers-src", default=None, help="Custom transformers source path")
    parser.add_argument("--keep-quant-model", action="store_true", help="Keep quantized model after eval")
    parser.add_argument("--limit", type=int, default=None, help="Limit eval examples per task")
    parser.add_argument("--skip-quant", action="store_true", help="Skip quantization, reuse existing quant dir")
    parser.add_argument("--force-llm-mode", action="store_true",
                        help="Force LLM mode (skip MLLM detection, for text-only models with vision config)")
    args = parser.parse_args()

    # Insert custom transformers before any import
    if args.transformers_src:
        # Use the compatibility patcher from research-20260403
        compat_dir = str(Path(__file__).resolve().parent.parent.parent / "research-20260403" / "scripts")
        sys.path.insert(0, compat_dir)
        from model_utils import enable_transformers_source
        enable_transformers_source(args.transformers_src)
        sys.path.pop(0)  # remove compat_dir after import
        print(f"[Q&E] Using custom transformers: {args.transformers_src}")

    # Parse device: set CUDA_VISIBLE_DEVICES at process level, always use cuda:0 internally
    device_str = args.device
    if device_str.startswith("cuda:"):
        gpu_idx = device_str.split(":")[1]
    elif device_str == "cuda":
        gpu_idx = "0"
    else:
        gpu_idx = "0"

    # Only set if not already restricted
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu_idx

    # Trust remote code for datasets that need it (e.g. math_qa, medmcqa)
    os.environ.setdefault("HF_DATASETS_TRUST_REMOTE_CODE", "1")

    import torch
    import lm_eval
    from lm_eval.utils import make_table
    from auto_round import AutoRound
    from auto_round.utils import clear_memory

    # Force LLM mode: monkey-patch MLLM detection to return False
    if args.force_llm_mode:
        import auto_round.autoround as _ar_mod
        _ar_mod.is_mllm_model = lambda *a, **kw: False
        print("[Q&E] Forced LLM mode (MLLM detection disabled)")

    model_short = Path(args.model).name
    os.makedirs(args.output_dir, exist_ok=True)
    eval_out = os.path.join(args.output_dir, f"eval_{model_short}_{args.calib_name}.json")

    if os.path.exists(eval_out):
        print(f"[Q&E] SKIP: {eval_out} already exists")
        return

    print("=" * 70)
    print(f"[Q&E] Model:  {model_short}")
    print(f"[Q&E] Calib:  {args.calib_name} -> {args.calib_path}")
    print(f"[Q&E] Device: {args.device}")
    print(f"[Q&E] Tasks:  {args.tasks}")
    print("=" * 70)

    # -- Load calibration data (handle both JSON array and JSONL) ---
    calib_path = args.calib_path
    calib_path_to_use = calib_path
    tmp_jsonl = None

    # If .json file is actually JSONL (multi-line), convert to .jsonl for auto_round
    if calib_path.endswith(".json"):
        with open(calib_path) as f:
            first_line = f.readline().strip()
            second_line = f.readline().strip()
        if second_line and first_line.startswith("{"):
            # It's JSONL, not a JSON array -- create a .jsonl symlink/copy
            tmp_jsonl = calib_path + "l"  # .json -> .jsonl
            if not os.path.exists(tmp_jsonl):
                os.symlink(os.path.abspath(calib_path), tmp_jsonl)
            calib_path_to_use = tmp_jsonl
            print(f"[Q&E] Detected JSONL format, using: {calib_path_to_use}")

    # -- Phase 1: Quantize ------------------------------------------
    print("\n[Q&E] Phase 1: Quantization...")
    t0 = time.time()

    quant_dir = os.path.join(args.output_dir, f"_quant_tmp_{model_short}_{args.calib_name}")
    eval_folder = quant_dir
    user_model = None
    user_tokenizer = None

    if args.skip_quant and os.path.isdir(quant_dir) and any(
        f.endswith(".safetensors") for f in os.listdir(quant_dir)
    ):
        print(f"[Q&E] Skipping quantization -- reusing: {quant_dir}")
        quant_time = 0.0
    else:
        autoround = AutoRound(
            model=args.model,
            scheme=args.scheme,
            dataset=calib_path_to_use,
            iters=args.iters,
            seqlen=args.seqlen,
            nsamples=args.nsamples,
            batch_size=args.batch_size,
            device_map=0,
            low_gpu_mem_usage=False,
        )

        model, _ = autoround.quantize()
        user_model = model
        user_tokenizer = autoround.tokenizer
        quant_time = time.time() - t0
        print(f"[Q&E] Quantization done in {quant_time:.0f}s")

    patch_quantized_eval_config(eval_folder)

    # -- Phase 2: Evaluate (load quantized model from disk) ---------
    print("\n[Q&E] Phase 2: Evaluation...")
    t1 = time.time()

    from auto_round.eval.evaluation import prepare_model_for_eval, simple_evaluate, simple_evaluate_user_model

    if user_model is not None and user_tokenizer is not None:
        patch_lm_eval_in_memory_autocast()
        user_model = prepare_model_for_eval(user_model, "0", "auto")
        user_model.eval()
        print(f"[Q&E] Prepared in-memory model for eval on: {summarize_model_devices(user_model)}")
        tasks_list = args.tasks.split(",") if isinstance(args.tasks, str) else list(args.tasks)
        model_args = None
        eval_device_str = "cuda:0"
    else:
        from auto_round.eval.eval_cli import _eval_init

        tasks_list, model_args, eval_device_str = _eval_init(
            args.tasks,
            eval_folder,
            "cuda:0",  # always cuda:0 since CUDA_VISIBLE_DEVICES restricts to one GPU
            False,  # disable_trust_remote_code
        )

    all_results = {}
    for task in tasks_list:
        print(f"\n  Evaluating: {task}")
        try:
            if user_model is not None and user_tokenizer is not None:
                res = simple_evaluate_user_model(
                    user_model,
                    user_tokenizer,
                    tasks=task,
                    batch_size=args.eval_bs,
                    limit=args.limit,
                )
            else:
                res = simple_evaluate(
                    model="hf",
                    model_args=model_args,
                    tasks=task,
                    device=eval_device_str,
                    batch_size=args.eval_bs,
                    limit=args.limit,
                )
            if res and "results" in res:
                all_results.update(res["results"])
                print(make_table(res))
        except Exception as e:
            print(f"  [WARN] Failed to eval {task}: {e}")
            try:
                if user_model is not None and user_tokenizer is not None:
                    res = simple_evaluate_user_model(
                        user_model,
                        user_tokenizer,
                        tasks=task,
                        batch_size=1,
                        limit=args.limit,
                    )
                else:
                    res = simple_evaluate(
                        model="hf",
                        model_args=model_args,
                        tasks=task,
                        device=eval_device_str,
                        batch_size=1,
                        limit=args.limit,
                    )
                if res and "results" in res:
                    all_results.update(res["results"])
                    print(make_table(res))
            except Exception as e2:
                print(f"  [ERROR] Failed again: {e2}")

    eval_time = time.time() - t1
    print(f"\n[Q&E] Evaluation done in {eval_time:.0f}s")

    # -- Save results -----------------------------------------------
    output = {
        "model": model_short,
        "calib": args.calib_name,
        "scheme": args.scheme,
        "quant_time_sec": quant_time,
        "eval_time_sec": eval_time,
        "tasks": all_results,
    }
    with open(eval_out, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\n[Q&E] Results saved to: {eval_out}")

    if user_model is not None and 'autoround' in locals() and args.keep_quant_model:
        packed_model, folders = autoround.save_quantized(quant_dir, format="auto_round", return_folders=True)
        del packed_model
        eval_folder = folders[-1] if folders else quant_dir
        patch_quantized_eval_config(eval_folder)
        print(f"[Q&E] Saved quantized model to: {eval_folder}")

    # -- Cleanup ----------------------------------------------------
    if user_model is not None:
        del user_model
    if 'autoround' in locals():
        del autoround
    clear_memory()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if not args.keep_quant_model and os.path.isdir(quant_dir):
        shutil.rmtree(quant_dir)
        print(f"[Q&E] Cleaned up: {quant_dir}")

    print(f"\n[Q&E] ALL DONE: {model_short}/{args.calib_name}")
    print("=" * 70)


if __name__ == "__main__":
    main()
