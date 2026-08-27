#!/usr/bin/env python3
"""Validate a local Hugging Face checkpoint before a formal experiment.

The validator reads safetensors metadata without materializing tensor payloads.
It records an architecture signature and checks that the parameter count agrees
with the scale encoded in an experiment tag such as ``qwen3_14b``.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any, Iterable

from safetensors import safe_open


_SIZE_TOKEN = re.compile(r"(?:^|_)(\d+(?:p\d+)?)b(?:_|$)")


def expected_billions_from_tag(model_tag: str) -> float | None:
    """Return the model scale encoded by a normalized experiment tag."""

    matches = _SIZE_TOKEN.findall(model_tag.lower())
    if not matches:
        return None
    if len(matches) > 1:
        raise ValueError(f"ambiguous model scale in tag {model_tag!r}: {matches}")
    return float(matches[0].replace("p", "."))


def expected_parameter_interval(expected_billions: float) -> tuple[float, float]:
    """Return a conservative interval for marketing-scale model labels.

    Model-family labels are rounded rather than exact parameter counts.  A
    +/-25% interval accepts normal tied-embedding and architecture variation,
    while still rejecting the observed 0.6B checkpoint masquerading as 4B.
    """

    if not math.isfinite(expected_billions) or expected_billions <= 0:
        raise ValueError("expected model scale must be a positive finite number")
    return 0.75 * expected_billions, 1.25 * expected_billions


def _checkpoint_files(model_dir: Path) -> list[Path]:
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"invalid or empty weight_map: {index_path}")
        names = sorted({str(name) for name in weight_map.values()})
        files = [model_dir / name for name in names]
    else:
        single = model_dir / "model.safetensors"
        if single.is_file():
            files = [single]
        else:
            files = sorted(model_dir.glob("model-*.safetensors"))

    if not files:
        raise FileNotFoundError(f"no model safetensors checkpoint found under {model_dir}")
    missing = [str(path) for path in files if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"checkpoint index references missing files: {missing}")
    return files


def count_safetensors_parameters(files: Iterable[Path]) -> tuple[int, int, list[str]]:
    """Count stored parameters and tensors from safetensors headers only."""

    total_parameters = 0
    tensor_count = 0
    dtypes: set[str] = set()
    seen_names: set[str] = set()

    for checkpoint in files:
        with safe_open(checkpoint, framework="pt", device="cpu") as handle:
            for name in handle.keys():
                if name in seen_names:
                    raise ValueError(f"duplicate tensor {name!r} across checkpoint shards")
                seen_names.add(name)
                tensor_slice = handle.get_slice(name)
                shape = tensor_slice.get_shape()
                total_parameters += math.prod(shape)
                tensor_count += 1
                dtypes.add(str(tensor_slice.get_dtype()))

    return total_parameters, tensor_count, sorted(dtypes)


def _architecture_signature(config: dict[str, Any]) -> dict[str, Any]:
    fields = (
        "model_type",
        "architectures",
        "hidden_size",
        "intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "vocab_size",
        "tie_word_embeddings",
    )
    return {field: config.get(field) for field in fields if field in config}


def build_identity_report(
    model_dir: Path,
    model_tag: str,
    *,
    require_size_tag: bool = False,
) -> dict[str, Any]:
    model_dir = model_dir.resolve()
    config_path = model_dir / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"model config not found: {config_path}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    files = _checkpoint_files(model_dir)
    parameter_count, tensor_count, dtypes = count_safetensors_parameters(files)
    actual_billions = parameter_count / 1_000_000_000
    expected_billions = expected_billions_from_tag(model_tag)

    reasons: list[str] = []
    if expected_billions is None:
        scale_status = "unverified"
        interval = None
        if require_size_tag:
            reasons.append("model tag does not encode a size token such as 4b or 14b")
    else:
        lower, upper = expected_parameter_interval(expected_billions)
        interval = [lower, upper]
        scale_status = "passed" if lower <= actual_billions <= upper else "failed"
        if scale_status == "failed":
            reasons.append(
                f"checkpoint has {actual_billions:.6f}B stored parameters; "
                f"tag {model_tag!r} requires {lower:.3f}B--{upper:.3f}B"
            )

    passed = not reasons
    return {
        "schema_version": 1,
        "model_path": str(model_dir),
        "model_tag": model_tag,
        "architecture": _architecture_signature(config),
        "checkpoint": {
            "format": "safetensors",
            "files": [path.name for path in files],
            "file_count": len(files),
            "tensor_count": tensor_count,
            "dtypes": dtypes,
            "stored_parameter_count": parameter_count,
            "stored_parameter_billions": actual_billions,
            "checkpoint_bytes": sum(path.stat().st_size for path in files),
        },
        "scale_validation": {
            "status": scale_status,
            "expected_billions_from_tag": expected_billions,
            "accepted_interval_billions": interval,
            "require_size_tag": require_size_tag,
            "passed": passed,
            "reasons": reasons,
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--model-tag", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--require-size-tag", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = build_identity_report(
        args.model,
        args.model_tag,
        require_size_tag=args.require_size_tag,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not report["scale_validation"]["passed"]:
        print("model identity validation failed; refusing to start experiment")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
