"""Small loader shim for the Qwen3.5 hybrid text/vision checkpoint.

The repository's historical evaluators use ``AutoModelForCausalLM``.  The
released Qwen3.5 checkpoint advertises the multimodal
``Qwen3_5ForConditionalGeneration`` architecture, while some quantizers emit
the text-only ``qwen3_5_text`` config.  Keeping this distinction in one place
prevents every evaluator from silently selecting the wrong AutoModel class.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


def read_model_type(model_path: str | Path) -> str | None:
    config_path = Path(model_path) / "config.json"
    if not config_path.is_file():
        return None
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    return payload.get("model_type")


def load_transformers_model(
    model_path: str,
    *,
    dtype: torch.dtype,
    device: torch.device,
    trust_remote_code: bool = False,
    device_map: str | Mapping[str, int | str] | None = None,
    max_memory: Mapping[int | str, int | str] | None = None,
) -> tuple[Any, Any]:
    """Return ``(tokenizer, model)`` for regular and Qwen3.5 checkpoints."""

    model_type = read_model_type(model_path)
    tokenizer_kwargs: dict[str, Any] = {}
    if model_type in {"qwen3_5", "qwen3_5_text"}:
        # Transformers 5.x applies its Mistral-regex heuristic to local
        # tokenizers whose config omits transformers_version. Qwen3.5 uses a
        # Qwen2Tokenizer and ships its own pretokenizer in tokenizer.json;
        # explicitly keep that checkpoint-defined regex instead of applying
        # the unrelated Mistral rewrite (or emitting a false-positive warning).
        tokenizer_kwargs["fix_mistral_regex"] = False
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, trust_remote_code=trust_remote_code, **tokenizer_kwargs
    )
    if tokenizer.pad_token_id is None:
        fallback = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else tokenizer.bos_token_id
        if fallback is not None:
            tokenizer.pad_token_id = int(fallback)

    if model_type == "qwen3_5":
        # The base release is multimodal even when all evaluation inputs are
        # text-only.  Loading the advertised class preserves the full state
        # dict and exposes the same ``.logits`` interface as a causal LM.
        try:
            from transformers import Qwen3_5ForConditionalGeneration
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise RuntimeError(
                "Qwen3.5 requires a transformers build with "
                "Qwen3_5ForConditionalGeneration support."
            ) from exc

        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=dtype,
            trust_remote_code=trust_remote_code,
            low_cpu_mem_usage=True,
            device_map=device_map,
            max_memory=max_memory,
        )
    else:
        # This covers normal decoder-only checkpoints and AutoRound's
        # text-only qwen3_5_text export, for which the installed Transformers
        # mapping provides Qwen3_5ForCausalLM.
        config = AutoConfig.from_pretrained(model_path, trust_remote_code=trust_remote_code)
        # AutoRound exports Qwen3.5 text blocks under ``model.layers`` while
        # retaining the source model's nested block prefix in the saved
        # quantization metadata.  Normalize only the in-memory config used by
        # this loader; the original checkpoint remains unchanged for auditing.
        quant_config = getattr(config, "quantization_config", None)
        if model_type == "qwen3_5_text" and quant_config is not None:
            if hasattr(quant_config, "block_name_to_quantize"):
                quant_config.block_name_to_quantize = ["model.layers"]
            elif isinstance(quant_config, dict) and "block_name_to_quantize" in quant_config:
                quant_config["block_name_to_quantize"] = ["model.layers"]
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            config=config,
            torch_dtype=dtype,
            trust_remote_code=trust_remote_code,
            low_cpu_mem_usage=True,
            device_map=device_map,
            max_memory=max_memory,
        )
    if device_map is None:
        model = model.to(device)
    model.eval()
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    return tokenizer, model
