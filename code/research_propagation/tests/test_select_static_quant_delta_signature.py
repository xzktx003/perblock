from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

from safetensors.torch import save_file
import torch

MODULE_ROOT = Path(__file__).resolve().parents[1]
REPO_CODE = MODULE_ROOT.parent
for path in (REPO_CODE, MODULE_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from research_propagation.audit_packed_qdq import _unpack_gptq  # noqa: E402
from research_propagation.select_static_quant_delta_signature import (  # noqa: E402
    DEFAULT_MODULE_WEIGHTS,
    StaticSignatureConfig,
    select_static_quant_delta_signature,
)


def _pack_dense_3bit(values: torch.Tensor, *, axis: int) -> torch.Tensor:
    """Slow independent reference packer for 32 values -> 3 int32 words."""

    values = values.to(torch.int64).movedim(axis, 0)
    if values.shape[0] % 32:
        raise ValueError("three-bit reference input must be divisible by 32")
    packed_shape = (values.shape[0] // 32 * 3,) + tuple(values.shape[1:])
    packed = torch.zeros(packed_shape, dtype=torch.int64)
    for index in range(values.shape[0]):
        word = (index * 3) // 32
        offset = (index * 3) % 32
        packed[word] |= values[index] << offset
        if offset > 29:
            packed[word + 1] |= values[index] >> (32 - offset)
    return packed.to(torch.int32)


def _packed_w3_linear(prefix: str, *, residual: float) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    out_features = 32
    in_features = 128
    group_size = 128
    codes = torch.full((in_features, out_features), 4, dtype=torch.int32)
    qweight = _pack_dense_3bit(codes, axis=0)
    zero_points = torch.full((1, out_features), 4, dtype=torch.int32)
    qzeros = _pack_dense_3bit((zero_points - 1).t(), axis=0).t().contiguous()
    scales = torch.full((1, out_features), 0.125, dtype=torch.float16)
    _, qdq = _unpack_gptq(
        qweight,
        qzeros,
        scales,
        bits=3,
        group_size=group_size,
        shape=(out_features, in_features),
    )
    fp = qdq + residual
    return {
        prefix + ".qweight": qweight,
        prefix + ".qzeros": qzeros,
        prefix + ".scales": scales,
    }, fp


def _write_tiny_source_anchor(tmp_path: Path) -> tuple[Path, Path]:
    source = tmp_path / "source"
    anchor = tmp_path / "anchor"
    source.mkdir()
    anchor.mkdir()
    anchor_tensors: dict[str, torch.Tensor] = {}
    source_tensors: dict[str, torch.Tensor] = {}
    specs = [
        ("model.layers.0.mlp.down_proj", 0.010),
        ("model.layers.1.mlp.down_proj", 0.250),
        ("model.layers.2.self_attn.q_proj", 0.200),
    ]
    for prefix, residual in specs:
        packed, fp = _packed_w3_linear(prefix, residual=residual)
        anchor_tensors.update(packed)
        source_tensors[prefix + ".weight"] = fp
    save_file(source_tensors, source / "model.safetensors", metadata={"format": "pt"})
    save_file(anchor_tensors, anchor / "model.safetensors", metadata={"format": "pt"})
    (anchor / "quantization_config.json").write_text(
        json.dumps(
            {
                "bits": 3,
                "group_size": 128,
                "packing_format": "auto_round:auto_gptq",
            }
        ),
        encoding="utf-8",
    )
    return source, anchor


def test_static_signature_selects_blocks_from_outcome_blind_weight_features(tmp_path: Path) -> None:
    source, anchor = _write_tiny_source_anchor(tmp_path)
    result = select_static_quant_delta_signature(
        source_fp=source,
        anchor=anchor,
        config=StaticSignatureConfig(
            top_k=2,
            depth=3,
            max_samples_per_tensor=257,
            module_weights=dict(DEFAULT_MODULE_WEIGHTS),
        ),
    )

    assert result["selected_blocks"] == [1, 2]
    assert result["provenance"] == {
        "uses_source_fp_weights": True,
        "uses_anchor_packed_qdq": True,
        "uses_candidate_checkpoints": False,
        "uses_heldout_losses": False,
        "uses_task_metrics": False,
        "uses_historical_rankings": False,
        "outcome_blind": True,
    }
    assert result["group_size"] == 128
    assert result["bits"] == 3
    assert [row["block"] for row in result["ranked_blocks"]] == [1, 2, 0]
    assert all(0 < row["sampled_elements"] <= 257 for row in result["tensor_signatures"])


def test_static_signature_is_deterministic_for_sampled_tensors(tmp_path: Path) -> None:
    source, anchor = _write_tiny_source_anchor(tmp_path)
    config = StaticSignatureConfig(
        top_k=2,
        depth=None,
        max_samples_per_tensor=113,
        module_weights=dict(DEFAULT_MODULE_WEIGHTS),
    )

    first = select_static_quant_delta_signature(source_fp=source, anchor=anchor, config=config)
    second = select_static_quant_delta_signature(source_fp=source, anchor=anchor, config=config)

    assert first["selected_blocks"] == second["selected_blocks"]
    first_scores = [
        (row["block"], row["static_signature_score"]) for row in first["ranked_blocks"]
    ]
    second_scores = [
        (row["block"], row["static_signature_score"]) for row in second["ranked_blocks"]
    ]
    assert first_scores == second_scores


def test_static_signature_cli_writes_provenance_manifest(tmp_path: Path) -> None:
    source, anchor = _write_tiny_source_anchor(tmp_path)
    output = tmp_path / "static_signature.json"

    completed = subprocess.run(
        [
            sys.executable,
            str(MODULE_ROOT / "select_static_quant_delta_signature.py"),
            "--source-fp",
            str(source),
            "--anchor",
            str(anchor),
            "--output",
            str(output),
            "--top-k",
            "1",
            "--depth",
            "3",
            "--max-samples-per-tensor",
            "97",
        ],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    console = json.loads(completed.stdout)
    manifest = json.loads(output.read_text(encoding="utf-8"))
    assert console["selected_blocks"] == [1]
    assert manifest["selected_blocks"] == [1]
    assert manifest["provenance"]["outcome_blind"] is True
    assert manifest["provenance"]["uses_candidate_checkpoints"] is False
