#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import torch


def patch_huggingface_hub_compatibility() -> None:
    try:
        import huggingface_hub
        from huggingface_hub import constants
        import huggingface_hub.dataclasses as hub_dataclasses
    except ImportError:
        return

    if not hasattr(huggingface_hub, "is_offline_mode"):
        def is_offline_mode() -> bool:
            return bool(getattr(constants, "HF_HUB_OFFLINE", False))

        huggingface_hub.is_offline_mode = is_offline_mode

    if not hasattr(hub_dataclasses, "validate_typed_dict"):
        def validate_typed_dict(_typed_dict: Any, _values: Any) -> None:
            return

        hub_dataclasses.validate_typed_dict = validate_typed_dict

    if not getattr(hub_dataclasses, "_autoround_relaxed_type_validator", False):
        original_type_validator = hub_dataclasses.type_validator

        def relaxed_type_validator(name: str, value: Any, expected_type: Any) -> None:
            try:
                original_type_validator(name, value, expected_type)
            except TypeError:
                return

        hub_dataclasses.type_validator = relaxed_type_validator
        hub_dataclasses._autoround_relaxed_type_validator = True

    union_type = getattr(types, "UnionType", None)
    if union_type is not None and union_type not in hub_dataclasses._BASIC_TYPE_VALIDATORS:
        hub_dataclasses._BASIC_TYPE_VALIDATORS[union_type] = hub_dataclasses._validate_union


def patch_transformers_dependency_checks() -> None:
    module_name = "transformers.dependency_versions_check"
    if module_name in sys.modules:
        return

    shim = types.ModuleType(module_name)

    def dep_version_check(_pkg: str, _hint: str | None = None) -> None:
        return

    shim.dep_version_check = dep_version_check
    sys.modules[module_name] = shim


def patch_transformers_runtime_compatibility() -> None:
    try:
        import transformers
    except ImportError:
        return

    def set_seed(seed: int) -> None:
        import random

        random.seed(seed)
        try:
            import numpy as np

            np.random.seed(seed)
        except ImportError:
            pass
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    transformers.set_seed = set_seed

    if hasattr(transformers, "DynamicCache"):
        transformers.HybridCache = transformers.DynamicCache

        try:
            import transformers.cache_utils as cache_utils
        except ImportError:
            cache_utils = None

        if cache_utils is not None:
            cache_utils.HybridCache = cache_utils.DynamicCache

        class_to_module = getattr(transformers, "_class_to_module", None)
        if isinstance(class_to_module, dict):
            class_to_module["HybridCache"] = "cache_utils"


def enable_transformers_source(transformers_src: str | None) -> None:
    if not transformers_src:
        return
    source_root = Path(transformers_src).expanduser().resolve()
    source_path = source_root / "src" if (source_root / "src").exists() else source_root
    if not source_path.exists():
        raise FileNotFoundError(f"transformers source path does not exist: {source_path}")
    patch_huggingface_hub_compatibility()
    patch_transformers_dependency_checks()
    if str(source_path) not in sys.path:
        sys.path.insert(0, str(source_path))
    patch_transformers_runtime_compatibility()


def read_model_config(model_path: str | Path) -> dict[str, Any]:
    root = Path(model_path)
    for candidate in (root / "config.json", root / "configuration.json"):
        if candidate.exists():
            return json.loads(candidate.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"Unable to locate config.json under {root}")


def read_model_type(model_path: str | Path) -> str:
    return str(read_model_config(model_path).get("model_type", ""))


def is_autoround_quantized_checkpoint(model_path: str | Path) -> bool:
    root = Path(model_path)
    if (root / "quantization_config.json").exists():
        return True

    config_path = root / "config.json"
    if not config_path.exists():
        return False

    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except Exception:
        return False

    quantization_config = config.get("quantization_config")
    return isinstance(quantization_config, dict) and quantization_config.get("quant_method") == "auto-round"


def build_device_map(device: str | None) -> str | dict[str, str] | None:
    if device is None or device == "":
        return None
    if any(device.startswith(prefix) for prefix in ("cuda", "cpu", "xpu", "hpu", "mps")):
        return {"": device}
    return device


def prepare_tokenizer(tokenizer) -> Any:
    if tokenizer.pad_token_id is None:
        fallback = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else tokenizer.bos_token_id
        if fallback is not None:
            tokenizer.pad_token_id = int(fallback)
    return tokenizer


def load_tokenizer_and_model(
    model_path: str,
    dtype: torch.dtype,
    device: str | None,
    trust_remote_code: bool = False,
    transformers_src: str | None = None,
):
    enable_transformers_source(transformers_src)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = prepare_tokenizer(
        AutoTokenizer.from_pretrained(model_path, trust_remote_code=trust_remote_code)
    )
    device_map = build_device_map(device)
    model_type = read_model_type(model_path)

    if model_type == "qwen3_5":
        if is_autoround_quantized_checkpoint(model_path):
            import auto_round

        try:
            from transformers import Qwen3_5ForConditionalGeneration
        except ImportError as exc:
            raise RuntimeError(
                "Qwen3.5 requires a newer transformers checkout. Pass --transformers-src "
                "research/research-20260403/third_party/transformers_main."
            ) from exc

        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            model_path,
            trust_remote_code=trust_remote_code,
            torch_dtype=dtype,
            device_map=device_map,
        )
        model.eval()
        return tokenizer, model

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=trust_remote_code,
        torch_dtype=dtype,
        device_map=device_map,
    )
    model.eval()
    return tokenizer, model


def locate_decoder_layers_with_prefix(model: torch.nn.Module) -> tuple[str, list[torch.nn.Module]]:
    candidates: list[tuple[str, Any]] = [
        (
            "model.language_model.layers",
            getattr(getattr(getattr(model, "model", None), "language_model", None), "layers", None),
        ),
        (
            "language_model.layers",
            getattr(getattr(model, "language_model", None), "layers", None),
        ),
        ("model.layers", getattr(getattr(model, "model", None), "layers", None)),
        ("transformer.h", getattr(getattr(model, "transformer", None), "h", None)),
        ("gpt_neox.layers", getattr(getattr(model, "gpt_neox", None), "layers", None)),
    ]
    for prefix, layers in candidates:
        if layers is not None and len(layers) > 0:
            return prefix, list(layers)
    raise RuntimeError("Unable to locate decoder layers.")


def locate_decoder_layers(model: torch.nn.Module) -> list[torch.nn.Module]:
    return locate_decoder_layers_with_prefix(model)[1]