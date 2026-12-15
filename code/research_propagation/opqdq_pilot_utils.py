"""Pure helpers for the OPQDQ single-block development pilot.

OPQDQ here means *occupancy-conditioned policy QDQ repair*: calibration text is
sampled from a packed quantized anchor, then the local AutoRound path optimizes
only quantizer parameters for one selected decoder block.  These helpers avoid
CUDA/heavy imports so they can be unit-tested before launching any GPU job.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
from typing import Iterable, Literal


CONTROL_ARMS = ("policy", "static")
DEFAULT_DATASET_ID = "Salesforce/wikitext:wikitext-2-raw-v1:train"
DEFAULT_SOURCE_MODEL = "/models/Llama-3.1-8B-Instruct"
DEFAULT_ANCHOR_MODEL = (
    "code/research_propagation/results/llama31_8b_w3_full_budget_autoround"
)


@dataclass(frozen=True)
class OPQDQPilotConfig:
    """Serializable, reviewer-visible configuration for the first pilot."""

    source_model: str = DEFAULT_SOURCE_MODEL
    anchor_model: str = DEFAULT_ANCHOR_MODEL
    output_root: str = "code/research_propagation/results/opqdq_llama31_8b_block28"
    block: int = 28
    bits: int = 3
    group_size: int = 128
    seqlen: int = 2048
    prompt_tokens: int = 1024
    continuation_tokens: int = 1024
    nsamples: int = 16
    iters: int = 8
    batch_size: int = 1
    seed: int = 42
    dataset_id: str = DEFAULT_DATASET_ID
    model_type: str = "llama"
    num_hidden_layers: int = 32

    def validate(self) -> None:
        validate_pilot_config(self)


def parse_visible_devices(value: str | None) -> list[str]:
    """Return concrete CUDA device tokens from CUDA_VISIBLE_DEVICES."""

    if value is None:
        return []
    tokens = [token.strip() for token in value.split(",") if token.strip()]
    return [token for token in tokens if token not in {"-1", "none", "None", "cpu", "CPU"}]


def require_single_visible_gpu(environ: dict[str, str] | None = None) -> str:
    """Hard-stop unless exactly one CUDA device is visible."""

    env = os.environ if environ is None else environ
    devices = parse_visible_devices(env.get("CUDA_VISIBLE_DEVICES"))
    if len(devices) != 1:
        raise ValueError(
            "OPQDQ pilot must run with exactly one visible GPU; set "
            f"CUDA_VISIBLE_DEVICES to one id, got {devices or 'unset/CPU'}"
        )
    return devices[0]


def validate_pilot_config(config: OPQDQPilotConfig) -> None:
    """Validate frozen protocol constraints before any heavy import."""

    if config.block != 28:
        raise ValueError("first OPQDQ pilot is frozen to TCAP-selected block 28")
    if config.bits != 3 or config.group_size != 128:
        raise ValueError("first OPQDQ pilot is frozen to W3/G128")
    if config.iters != 8:
        raise ValueError("first OPQDQ pilot must use exactly 8 optimizer steps")
    if config.prompt_tokens <= 0 or config.continuation_tokens <= 0:
        raise ValueError("prompt and continuation token budgets must be positive")
    if config.prompt_tokens + config.continuation_tokens != config.seqlen:
        raise ValueError("prompt + continuation tokens must equal seqlen")
    if config.nsamples <= 0 or config.batch_size <= 0:
        raise ValueError("nsamples and batch_size must be positive")
    if config.model_type != "llama":
        raise ValueError("first OPQDQ pilot is scoped to Llama-family blocks")
    if not (0 <= config.block < config.num_hidden_layers):
        raise ValueError("selected block is outside model depth")


def dataset_path(output_root: str | Path, arm: Literal["policy", "static"]) -> Path:
    if arm not in CONTROL_ARMS:
        raise ValueError(f"unknown OPQDQ arm: {arm}")
    return Path(output_root) / "data" / f"{arm}_wikitext_train_prompts.jsonl"


def metadata_path(output_root: str | Path, arm: Literal["policy", "static"]) -> Path:
    if arm not in CONTROL_ARMS:
        raise ValueError(f"unknown OPQDQ arm: {arm}")
    return Path(output_root) / f"{arm}_metadata.json"


def training_output_dir(output_root: str | Path, arm: Literal["policy", "static"]) -> Path:
    if arm not in CONTROL_ARMS:
        raise ValueError(f"unknown OPQDQ arm: {arm}")
    return Path(output_root) / f"{arm}_block28_autoround_w3g128"


def join_text(prompt: str, continuation: str) -> str:
    """Join prompt and continuation without injecting an artificial separator."""

    return f"{prompt}{continuation}"


def make_dataset_record(
    *,
    sample_id: int,
    arm: Literal["policy", "static"],
    prompt_text: str,
    continuation_text: str,
    prompt_token_count: int,
    continuation_token_count: int,
) -> dict[str, object]:
    """Build one JSONL row consumed by AutoRound's local dataset loader."""

    if arm not in CONTROL_ARMS:
        raise ValueError(f"unknown OPQDQ arm: {arm}")
    if prompt_token_count <= 0 or continuation_token_count <= 0:
        raise ValueError("token counts must be positive")
    return {
        "text": join_text(prompt_text, continuation_text),
        "sample_id": int(sample_id),
        "arm": arm,
        "prompt_token_count": int(prompt_token_count),
        "continuation_token_count": int(continuation_token_count),
        "source_split": "wikitext-2-raw-v1/train",
    }


def write_jsonl(path: str | Path, rows: Iterable[dict[str, object]]) -> int:
    """Write JSONL rows and return the count."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with target.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            count += 1
    return count


def build_sparse_layer_config(
    *,
    block: int,
    depth: int,
    model_type: str,
    bits: int,
) -> dict[str, object]:
    """Return the sparse AutoRound scope without importing transformers/torch."""

    if model_type not in {"llama", "qwen3"}:
        raise ValueError("sparse pilot supports llama/qwen3 naming only")
    if not (0 <= block < depth):
        raise ValueError("block index out of range")
    projections = (
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
    )
    layers = {
        f"model.layers.{i}.{suffix}": {"bits": bits if i == block else 16}
        for i in range(depth)
        for suffix in projections
    }
    layers["lm_head"] = {"bits": 16}
    return {
        "layer_config": layers,
        "to_quant_block_names": [[f"model.layers.{block}"]],
    }


def build_provenance(
    *,
    config: OPQDQPilotConfig,
    arm: Literal["policy", "static"],
    data_file: str | Path,
    output_dir: str | Path,
    visible_gpu: str | None,
    row_count: int,
) -> dict[str, object]:
    """Reviewer-facing provenance for a pilot artifact."""

    if arm not in CONTROL_ARMS:
        raise ValueError(f"unknown OPQDQ arm: {arm}")
    objective = (
        "anchor_sampled_policy_occupancy"
        if arm == "policy"
        else "matched_static_true_wikitext_continuation"
    )
    return {
        "method": "opqdq_student_occupancy_conditioned_quantizer_only_repair",
        "status": "development_pilot_not_sota_claim",
        "control_arm": arm,
        "objective_data": objective,
        "config": asdict(config),
        "data_file": str(data_file),
        "output_dir": str(output_dir),
        "row_count": int(row_count),
        "visible_gpu": visible_gpu,
        "trainable_scope": "autoround_rounding_clipping_scale_only",
        "base_weights_frozen": True,
        "policy_is_offline_rollout_cache": arm == "policy",
        "not_claimed_as_live_online_policy_training": True,
        "same_prompt_budget_as_control": True,
        "same_optimizer_steps_as_control": True,
        "expected_gate": {
            "primary": "policy arm beats static same-block control on held-out WikiText/C4 PPL at identical W3/G128 and 8 steps",
            "safety": "no regression larger than tolerated anchor delta before six-task evaluation",
        },
    }
