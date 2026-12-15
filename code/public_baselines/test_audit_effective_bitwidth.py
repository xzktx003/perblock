import json

from safetensors.torch import save_file
import torch

from audit_effective_bitwidth import (
    TensorInfo,
    algorithmic_bit_cost,
    iter_safetensor_info,
    packed_payload_bit_cost,
)


def test_algorithmic_bit_cost_counts_group_and_residual_overhead():
    tensors = [
        TensorInfo("model.layers.0.self_attn.q_proj.weight", (4, 8), "BF16"),
        TensorInfo("model.embed_tokens.weight", (10, 4), "BF16"),
    ]
    result = algorithmic_bit_cost(
        tensors,
        weight_bits=3,
        group_size=4,
        scale_bits=16,
        zero_bits=3,
        residual_bits=16,
    )
    assert result["total_logical_parameters"] == 72
    assert result["quantized_parameters"] == 32
    assert result["group_count"] == 8
    assert result["code_bits"] == 96
    assert result["scale_bits"] == 128
    assert result["zero_point_bits"] == 24
    assert result["residual_parameter_bits"] == 640
    assert result["total_bits"] == 888
    assert result["effective_average_bits"] == 888 / 72


def test_symmetric_format_has_no_zero_point_cost_and_counts_transform():
    tensors = [
        TensorInfo("model.layers.3.mlp.down_proj.weight", (2, 5), "BF16"),
        TensorInfo("model.norm.weight", (2,), "BF16"),
    ]
    result = algorithmic_bit_cost(
        tensors,
        weight_bits=3,
        group_size=4,
        scale_bits=16,
        zero_bits=0,
        residual_bits=16,
        extra_transform_elements=3,
        transform_bits=8,
    )
    assert result["group_count"] == 4
    assert result["zero_point_bits"] == 0
    assert result["transform_bits"] == 24
    assert result["total_bits"] == 30 + 64 + 32 + 24


def test_indexed_overlay_audits_active_keys_and_reports_physical_storage(tmp_path):
    save_file(
        {
            "model.layers.0.self_attn.q_proj.qweight": torch.zeros((2, 4), dtype=torch.int32),
            "stale.tensor": torch.zeros((3,), dtype=torch.float16),
        },
        tmp_path / "base.safetensors",
    )
    save_file(
        {
            "model.layers.0.self_attn.q_proj.qweight": torch.ones((2, 4), dtype=torch.int32),
            "model.norm.weight": torch.ones((2,), dtype=torch.float16),
        },
        tmp_path / "patch.safetensors",
    )
    nested_shard = tmp_path / "nested" / "extra.safetensors"
    nested_shard.parent.mkdir()
    save_file({"extra.tensor": torch.ones((1,), dtype=torch.float16)}, nested_shard)
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "model.layers.0.self_attn.q_proj.qweight": "patch.safetensors",
                    "model.norm.weight": "patch.safetensors",
                    "extra.tensor": "nested/extra.safetensors",
                }
            }
        )
    )

    infos = list(iter_safetensor_info(tmp_path))
    assert {tensor.name for tensor in infos} == {
        "model.layers.0.self_attn.q_proj.qweight",
        "model.norm.weight",
        "extra.tensor",
    }
    cost = packed_payload_bit_cost(tmp_path, logical_parameters=10)
    assert cost["tensor_count"] == 3
    assert cost["payload_bits"] == 2 * 4 * 32 + 3 * 16
    assert cost["physical_safetensors_file_bytes"] == sum(
        path.stat().st_size for path in tmp_path.rglob("*.safetensors")
    )
