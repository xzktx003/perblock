#!/usr/bin/env python3
"""Run the OPQDQ single-block development pilot.

This script is intentionally narrow:

* Llama-3.1-8B-Instruct source model.
* packed W3/G128 AutoRound anchor provides policy-occupancy samples.
* exactly one TCAP-selected block (28) is optimized.
* exactly eight AutoRound optimizer steps are used per arm.
* static control uses the same WikiText train prompts and true continuations.

The policy arm is an offline rollout-cache pilot, not live online policy
training.  It is designed to be launched serially on one visible GPU after
review; importing the module does not touch CUDA.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import sys
from typing import Literal

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from research_propagation.opqdq_pilot_utils import (  # noqa: E402
    CONTROL_ARMS,
    OPQDQPilotConfig,
    build_provenance,
    build_sparse_layer_config,
    dataset_path,
    make_dataset_record,
    metadata_path,
    require_single_visible_gpu,
    training_output_dir,
    validate_pilot_config,
    write_jsonl,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=("preflight", "make-data", "train", "train-pair"),
        help="preflight does not load model weights; make-data/train are GPU jobs.",
    )
    parser.add_argument("--source-model", default=OPQDQPilotConfig.source_model)
    parser.add_argument("--anchor-model", default=OPQDQPilotConfig.anchor_model)
    parser.add_argument("--output-root", default=OPQDQPilotConfig.output_root)
    parser.add_argument("--block", type=int, default=28)
    parser.add_argument("--nsamples", type=int, default=16)
    parser.add_argument("--seqlen", type=int, default=2048)
    parser.add_argument("--prompt-tokens", type=int, default=1024)
    parser.add_argument("--continuation-tokens", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--arm", choices=CONTROL_ARMS, default="policy")
    parser.add_argument("--export-format", default="auto_round")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Passed to transformers/AutoRound model loading.",
    )
    parser.add_argument(
        "--allow-missing-models-in-preflight",
        action="store_true",
        help="Only for dry config review on a host without local checkpoints.",
    )
    return parser.parse_args()


def config_from_args(args: argparse.Namespace) -> OPQDQPilotConfig:
    return OPQDQPilotConfig(
        source_model=args.source_model,
        anchor_model=args.anchor_model,
        output_root=args.output_root,
        block=args.block,
        nsamples=args.nsamples,
        seqlen=args.seqlen,
        prompt_tokens=args.prompt_tokens,
        continuation_tokens=args.continuation_tokens,
        batch_size=args.batch_size,
        seed=args.seed,
    )


def _check_local_path(path: str, label: str, allow_missing: bool) -> None:
    if path.startswith("/") or path.startswith("code/") or path.startswith("./"):
        if not Path(path).exists() and not allow_missing:
            raise FileNotFoundError(f"{label} does not exist: {path}")


def preflight(config: OPQDQPilotConfig, *, allow_missing_models: bool) -> dict[str, object]:
    validate_pilot_config(config)
    _check_local_path(config.source_model, "source model", allow_missing_models)
    _check_local_path(config.anchor_model, "packed quantized anchor", allow_missing_models)
    sparse = build_sparse_layer_config(
        block=config.block,
        depth=config.num_hidden_layers,
        model_type=config.model_type,
        bits=config.bits,
    )
    selected_quant_layers = [
        name
        for name, item in sparse["layer_config"].items()
        if isinstance(item, dict) and item.get("bits") == config.bits
    ]
    return {
        "status": "ok",
        "config": asdict(config),
        "selected_block": f"model.layers.{config.block}",
        "selected_quant_layer_count": len(selected_quant_layers),
        "to_quant_block_names": sparse["to_quant_block_names"],
        "policy_dataset": str(dataset_path(config.output_root, "policy")),
        "static_dataset": str(dataset_path(config.output_root, "static")),
        "policy_output_dir": str(training_output_dir(config.output_root, "policy")),
        "static_output_dir": str(training_output_dir(config.output_root, "static")),
        "note": "preflight does not load weights or touch CUDA",
    }


def _load_prompt_token_pairs(config: OPQDQPilotConfig, tokenizer):
    """Return train-only prompt/true-continuation token pairs."""

    from datasets import load_dataset

    dataset = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    text = "\n\n".join(row["text"] for row in dataset if row.get("text", "").strip())
    token_ids = tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
    window = config.prompt_tokens + config.continuation_tokens
    needed = config.nsamples * window
    if token_ids.numel() < needed:
        raise RuntimeError(
            f"WikiText train token budget too small: need {needed}, got {token_ids.numel()}"
        )
    pairs = []
    for index in range(config.nsamples):
        start = index * window
        prompt = token_ids[start : start + config.prompt_tokens]
        continuation = token_ids[
            start + config.prompt_tokens : start + config.prompt_tokens + config.continuation_tokens
        ]
        pairs.append((prompt, continuation))
    return pairs


def make_data(config: OPQDQPilotConfig, *, trust_remote_code: bool, dtype: str) -> dict[str, object]:
    """Generate matched policy/static JSONL datasets from WikiText train prompts."""

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    visible_gpu = require_single_visible_gpu()
    validate_pilot_config(config)
    tokenizer = AutoTokenizer.from_pretrained(
        config.source_model, trust_remote_code=trust_remote_code, use_fast=True
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    pairs = _load_prompt_token_pairs(config, tokenizer)
    torch_dtype = dtype if dtype != "auto" else "auto"
    anchor = AutoModelForCausalLM.from_pretrained(
        config.anchor_model,
        device_map={"": 0},
        torch_dtype=torch_dtype,
        trust_remote_code=trust_remote_code,
    )
    anchor.eval()

    policy_rows = []
    static_rows = []
    # The installed Transformers generation API does not accept a ``generator``
    # keyword for this model class.  Seed the single process instead; this keeps
    # the pilot deterministic without passing an unused model kwarg.
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    for sample_id, (prompt, true_continuation) in enumerate(pairs):
        input_ids = prompt.unsqueeze(0).to(anchor.device)
        with torch.no_grad():
            generated = anchor.generate(
                input_ids=input_ids,
                do_sample=True,
                temperature=0.8,
                top_p=0.95,
                max_new_tokens=config.continuation_tokens,
                min_new_tokens=config.continuation_tokens,
                pad_token_id=tokenizer.eos_token_id,
            )
        sampled_continuation = generated[0, input_ids.shape[-1] :]
        prompt_text = tokenizer.decode(prompt, skip_special_tokens=False)
        static_continuation_text = tokenizer.decode(true_continuation, skip_special_tokens=False)
        policy_continuation_text = tokenizer.decode(sampled_continuation, skip_special_tokens=False)
        # AutoRound's local JSONL loader re-tokenizes decoded strings.  BPE
        # boundary normalization can otherwise shorten an exactly 2048-token
        # tensor by a few dozen tokens and silently drop every row.  Add the
        # same deterministic natural-text tail to both matched arms; the
        # loader truncates it back to the frozen 2048-token budget.
        calibration_tail = "\n" + (" the" * 256)
        policy_rows.append(
            make_dataset_record(
                sample_id=sample_id,
                arm="policy",
                prompt_text=prompt_text,
                continuation_text=policy_continuation_text + calibration_tail,
                prompt_token_count=config.prompt_tokens,
                continuation_token_count=int(sampled_continuation.numel()),
            )
        )
        static_rows.append(
            make_dataset_record(
                sample_id=sample_id,
                arm="static",
                prompt_text=prompt_text,
                continuation_text=static_continuation_text + calibration_tail,
                prompt_token_count=config.prompt_tokens,
                continuation_token_count=int(true_continuation.numel()),
            )
        )

    counts = {
        "policy": write_jsonl(dataset_path(config.output_root, "policy"), policy_rows),
        "static": write_jsonl(dataset_path(config.output_root, "static"), static_rows),
    }
    for arm in CONTROL_ARMS:
        provenance = build_provenance(
            config=config,
            arm=arm,  # type: ignore[arg-type]
            data_file=dataset_path(config.output_root, arm),  # type: ignore[arg-type]
            output_dir=training_output_dir(config.output_root, arm),  # type: ignore[arg-type]
            visible_gpu=visible_gpu,
            row_count=counts[arm],
        )
        metadata_path(config.output_root, arm).write_text(
            json.dumps(provenance, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )
    return {
        "status": "ok",
        "visible_gpu": visible_gpu,
        "policy_rows": counts["policy"],
        "static_rows": counts["static"],
        "policy_dataset": str(dataset_path(config.output_root, "policy")),
        "static_dataset": str(dataset_path(config.output_root, "static")),
    }


def train_arm(
    config: OPQDQPilotConfig,
    arm: Literal["policy", "static"],
    *,
    export_format: str,
    trust_remote_code: bool,
) -> dict[str, object]:
    """Run one sparse AutoRound arm. Caller must launch arms serially."""

    from auto_round import AutoRound

    visible_gpu = require_single_visible_gpu()
    validate_pilot_config(config)
    data_file = dataset_path(config.output_root, arm)
    if not data_file.exists():
        raise FileNotFoundError(f"run make-data before train; missing {data_file}")

    sparse_kwargs = build_sparse_layer_config(
        block=config.block,
        depth=config.num_hidden_layers,
        model_type=config.model_type,
        bits=config.bits,
    )
    out_dir = training_output_dir(config.output_root, arm)
    autoround = AutoRound(
        config.source_model,
        scheme=f"W{config.bits}A16",
        bits=config.bits,
        group_size=config.group_size,
        sym=True,
        dataset=str(data_file),
        seqlen=config.seqlen,
        nsamples=config.nsamples,
        iters=config.iters,
        batch_size=config.batch_size,
        device_map="0",
        seed=config.seed,
        low_gpu_mem_usage=True,
        trust_remote_code=trust_remote_code,
        quantization_objective="mse",
        **sparse_kwargs,
    )
    autoround.quantize_and_save(output_dir=str(out_dir), format=export_format)

    # AutoRound historically logs cache failures and exits 0.  Do not turn
    # that silent no-op into a claimed training result.
    if not out_dir.is_dir() or not (out_dir / "config.json").is_file():
        raise RuntimeError(
            f"AutoRound produced no checkpoint for {arm}; refusing to write a completed metadata receipt: {out_dir}"
        )

    provenance = build_provenance(
        config=config,
        arm=arm,
        data_file=data_file,
        output_dir=out_dir,
        visible_gpu=visible_gpu,
        row_count=config.nsamples,
    )
    provenance["autoround_export_format"] = export_format
    provenance["train_status"] = "completed"
    metadata_path(config.output_root, arm).write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return {
        "status": "ok",
        "arm": arm,
        "output_dir": str(out_dir),
        "metadata": str(metadata_path(config.output_root, arm)),
    }


def main() -> None:
    args = parse_args()
    config = config_from_args(args)
    if args.command == "preflight":
        result = preflight(config, allow_missing_models=args.allow_missing_models_in_preflight)
    elif args.command == "make-data":
        result = make_data(config, trust_remote_code=args.trust_remote_code, dtype=args.dtype)
    elif args.command == "train":
        result = train_arm(
            config,
            args.arm,  # type: ignore[arg-type]
            export_format=args.export_format,
            trust_remote_code=args.trust_remote_code,
        )
    else:
        results = []
        for arm in ("policy", "static"):
            results.append(
                train_arm(
                    replace(config),
                    arm,  # type: ignore[arg-type]
                    export_format=args.export_format,
                    trust_remote_code=args.trust_remote_code,
                )
            )
        result = {"status": "ok", "arms": results}
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
