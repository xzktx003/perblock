from __future__ import annotations

import json
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file
import torch

from research_propagation.audit_packed_qdq import _unpack_gptq
from research_propagation.compose_gptq_blocks import (
    _convert_qzeros,
    _pack_zero_codes,
    _unpack_zero_codes,
    compose_checkpoint,
)


def _write_checkpoint(root: Path, values: dict[str, float], *, reverse: bool) -> None:
    root.mkdir()
    names = list(values)
    if reverse:
        names.reverse()
    midpoint = len(names) // 2
    weight_map = {}
    for index, shard_names in enumerate((names[:midpoint], names[midpoint:]), start=1):
        filename = f"model-{index:05d}-of-00002.safetensors"
        tensors = {name: torch.full((2,), values[name]) for name in shard_names}
        save_file(tensors, root / filename, metadata={"format": "pt"})
        weight_map.update({name: filename for name in shard_names})
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": len(names) * 8}, "weight_map": weight_map}),
        encoding="utf-8",
    )
    (root / "config.json").write_text('{"model_type":"tiny"}\n', encoding="utf-8")


def _read(root: Path, name: str) -> torch.Tensor:
    index_path = root / "model.safetensors.index.json"
    if index_path.is_file():
        index = json.loads(index_path.read_text())
        tensor_path = root / index["weight_map"][name]
    else:
        tensor_path = root / "model.safetensors"
    with safe_open(tensor_path, framework="pt", device="cpu") as handle:
        return handle.get_tensor(name)


def test_compose_replaces_only_certified_block_tensors(tmp_path: Path) -> None:
    names = {
        "model.embed_tokens.weight": 1.0,
        "model.layers.0.self_attn.q_proj.qweight": 2.0,
        "model.layers.0.input_layernorm.weight": 3.0,
        "model.layers.1.self_attn.q_proj.qweight": 4.0,
        "model.layers.1.input_layernorm.weight": 5.0,
        "lm_head.weight": 6.0,
    }
    anchor = tmp_path / "anchor"
    candidate = tmp_path / "candidate"
    output = tmp_path / "output"
    manifest_path = tmp_path / "manifest.json"
    _write_checkpoint(anchor, names, reverse=False)
    _write_checkpoint(candidate, {name: value + 10 for name, value in names.items()}, reverse=True)
    selection = tmp_path / "selection.json"
    selection.write_text(
        json.dumps(
            {
                "anchor": str(anchor.resolve()),
                "candidate": str(candidate.resolve()),
                "accepted_blocks": [1],
            }
        ),
        encoding="utf-8",
    )

    result = compose_checkpoint(
        anchor_root=anchor,
        candidate_root=candidate,
        selection_path=selection,
        output_root=output,
        manifest_path=manifest_path,
    )

    torch.testing.assert_close(_read(output, "model.layers.0.input_layernorm.weight"), torch.full((2,), 3.0))
    torch.testing.assert_close(_read(output, "model.layers.1.input_layernorm.weight"), torch.full((2,), 15.0))
    torch.testing.assert_close(_read(output, "model.layers.1.self_attn.q_proj.qweight"), torch.full((2,), 14.0))
    torch.testing.assert_close(_read(output, "lm_head.weight"), torch.full((2,), 6.0))
    assert json.loads((output / "config.json").read_text()) == {"model_type": "tiny"}
    assert result["accepted_blocks"] == [1]
    assert result["replaced_tensors"] == 2
    assert manifest_path.is_file()


def test_three_bit_zero_code_round_trip_crosses_word_boundaries() -> None:
    codes = torch.arange(70, dtype=torch.int64).remainder(8).reshape(2, 35)
    packed = _pack_zero_codes(codes, bits=3, packed_words=4)
    recovered = _unpack_zero_codes(packed, bits=3, out_features=35)

    torch.testing.assert_close(recovered, codes)


def test_convert_auto_gptq_qzeros_to_native_preserves_real_zeros() -> None:
    stored_auto_gptq = torch.arange(64, dtype=torch.int64).remainder(7).reshape(2, 32)
    packed = _pack_zero_codes(stored_auto_gptq, bits=3, packed_words=3)

    converted = _convert_qzeros(
        packed,
        bits=3,
        out_features=32,
        source_offset=1,
        target_offset=0,
    )
    native_codes = _unpack_zero_codes(converted, bits=3, out_features=32)

    torch.testing.assert_close(native_codes, stored_auto_gptq + 1)

    _, native_weights = _unpack_gptq(
        torch.zeros((3, 32), dtype=torch.int32),
        converted,
        torch.ones((1, 32), dtype=torch.float16),
        bits=3,
        group_size=32,
        shape=(32, 32),
        zero_point_offset=0,
    )
    torch.testing.assert_close(-native_weights[:, 0], (stored_auto_gptq + 1)[0].float())


def test_compose_bridges_candidate_qzeros_to_anchor_format(tmp_path: Path) -> None:
    qweight = "model.layers.0.self_attn.q_proj.qweight"
    qzeros = "model.layers.0.self_attn.q_proj.qzeros"
    scales = "model.layers.0.self_attn.q_proj.scales"
    anchor = tmp_path / "anchor"
    candidate = tmp_path / "candidate"
    output = tmp_path / "output"
    anchor.mkdir()
    candidate.mkdir()
    anchor_codes = torch.full((1, 32), 2, dtype=torch.int64)
    candidate_codes = torch.full((1, 32), 3, dtype=torch.int64)
    for root, codes, packing_format in (
        (anchor, anchor_codes, "auto_round"),
        (candidate, candidate_codes, "auto_round:auto_gptq"),
    ):
        tensors = {
            qweight: torch.ones((3, 32), dtype=torch.int32),
            qzeros: _pack_zero_codes(codes, bits=3, packed_words=3),
            scales: torch.ones((1, 32), dtype=torch.float16),
        }
        save_file(tensors, root / "model.safetensors", metadata={"format": "pt"})
        (root / "config.json").write_text('{"model_type":"tiny"}\n', encoding="utf-8")
        (root / "quantization_config.json").write_text(
            json.dumps(
                {
                    "bits": 3,
                    "group_size": 128,
                    "packing_format": packing_format,
                }
            ),
            encoding="utf-8",
        )
    selection = tmp_path / "selection.json"
    selection.write_text(
        json.dumps(
            {
                "anchor": str(anchor.resolve()),
                "candidate": str(candidate.resolve()),
                "accepted_blocks": [0],
            }
        ),
        encoding="utf-8",
    )

    result = compose_checkpoint(
        anchor_root=anchor,
        candidate_root=candidate,
        selection_path=selection,
        output_root=output,
        manifest_path=tmp_path / "manifest.json",
    )

    converted = _unpack_zero_codes(_read(output, qzeros), bits=3, out_features=32)
    torch.testing.assert_close(converted, candidate_codes + 1)
    assert result["packing_bridge"] == {
        "source_format": "auto_round:auto_gptq",
        "target_format": "auto_round",
        "converted_qzeros": 1,
        "dequantized_zero_points_preserved": True,
    }
