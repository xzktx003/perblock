from audit_effective_bitwidth import TensorInfo, algorithmic_bit_cost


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
