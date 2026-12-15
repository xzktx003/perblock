from __future__ import annotations

import json
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file
import torch
import pytest

from research_propagation.audit_packed_qdq import _unpack_gptq
from research_propagation.compose_gptq_blocks import (
    _convert_qzeros,
    _pack_zero_codes,
    _unpack_zero_codes,
    compose_checkpoint,
    _packing_spec,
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


def test_sparse_candidate_does_not_replace_unselected_anchor_with_float_weights(tmp_path: Path):
    anchor, candidate, output = (tmp_path/name for name in ('anchor', 'candidate', 'output'))
    anchor.mkdir()
    candidate.mkdir()
    old = {
        'model.layers.0.self_attn.q_proj.qweight': torch.tensor([11], dtype=torch.int32),
        'model.layers.1.self_attn.q_proj.qweight': torch.tensor([12], dtype=torch.int32),
        'model.layers.1.input_layernorm.weight': torch.tensor([1.0]),
        'lm_head.weight': torch.tensor([3.0]),
    }
    partial = {
        'model.layers.0.self_attn.q_proj.weight': torch.tensor([999.0]),
        'model.layers.1.self_attn.q_proj.qweight': torch.tensor([22], dtype=torch.int32),
        'model.layers.1.input_layernorm.weight': torch.tensor([2.0]),
        'lm_head.weight': torch.tensor([999.0]),
    }
    save_file(old, anchor/'model.safetensors')
    save_file(partial, candidate/'model.safetensors')
    (anchor/'config.json').write_text('{"model_type":"tiny"}')
    selection = tmp_path/'selection.json'
    selection.write_text(json.dumps({'accepted_blocks': [1]}))
    compose_checkpoint(anchor_root=anchor, candidate_root=candidate, selection_path=selection,
                       output_root=output, manifest_path=tmp_path/'composition.json')
    with safe_open(output/'model.safetensors', framework='pt') as f:
        assert set(f.keys()) == set(old)
        for name in old:
            expected = partial[name] if name.startswith('model.layers.1.') else old[name]
            torch.testing.assert_close(f.get_tensor(name), expected, rtol=0, atol=0)


def test_known_autoround_gptq_v1_metadata_has_explicit_offset(tmp_path):
    config = {'bits':3, 'group_size':128, 'quant_method':'gptq', 'provider':'auto-round', 'desc_act':False}
    path = tmp_path/'quantization_config.json'
    path.write_text(json.dumps(config))
    assert _packing_spec(tmp_path).zero_point_offset == 1
    config['desc_act'] = True
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError):
        _packing_spec(tmp_path)


@pytest.mark.parametrize('permuted', [False, True])
def test_redundant_group_index_must_be_sequential(tmp_path, permuted):
    anchor, candidate = tmp_path/'a', tmp_path/'c'
    anchor.mkdir(); candidate.mkdir()
    prefix = 'model.layers.0.self_attn.q_proj'
    tensors = {prefix+'.qweight': torch.zeros((3,32),dtype=torch.int32),
               prefix+'.qzeros': torch.zeros((2,3),dtype=torch.int32),
               prefix+'.scales': torch.ones((2,32),dtype=torch.float16)}
    save_file(tensors,anchor/'model.safetensors')
    groups = torch.arange(32,dtype=torch.int32)//16
    tensors[prefix+'.g_idx'] = groups.flip(0) if permuted else groups
    save_file(tensors,candidate/'model.safetensors')
    config = {'bits':3,'group_size':16,'packing_format':'auto_round:auto_gptq'}
    for root in (anchor,candidate):
        (root/'quantization_config.json').write_text(json.dumps(config))
        (root/'config.json').write_text('{}')
    selection = tmp_path/'selection.json'
    selection.write_text(json.dumps({'accepted_blocks':[0]}))
    kwargs = dict(anchor_root=anchor,candidate_root=candidate,selection_path=selection,
                  output_root=tmp_path/'out',manifest_path=tmp_path/'manifest.json')
    if permuted:
        with pytest.raises(ValueError,match='nonsequential'):
            compose_checkpoint(**kwargs)
    else:
        assert compose_checkpoint(**kwargs)['omitted_redundant_g_idx'] == [prefix+'.g_idx']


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


def test_native_output_preserves_zero_candidate_and_unselected_anchor(tmp_path: Path) -> None:
    anchor, candidate = tmp_path / "anchor", tmp_path / "candidate"
    for root, offset, sym in ((anchor, 1, True), (candidate, 0, False)):
        root.mkdir()
        tensors = {}
        for layer in (0, 1):
            prefix = f"model.layers.{layer}.self_attn.q_proj"
            codes = torch.full((1, 32), 3 if offset else 0, dtype=torch.int64)
            tensors[f"{prefix}.qzeros"] = _pack_zero_codes(codes, bits=3, packed_words=3)
            tensors[f"{prefix}.scales"] = torch.ones((1, 32), dtype=torch.float16)
            tensors[f"{prefix}.qweight"] = torch.zeros((3, 32), dtype=torch.int32)
        save_file(tensors, root / "model.safetensors")
        config = {"bits": 3, "group_size": 128, "sym": sym,
                  "packing_format": "auto_round:auto_gptq" if offset else "auto_round"}
        (root / "quantization_config.json").write_text(json.dumps(config))
        (root / "config.json").write_text(json.dumps({"quantization_config": config}))
    selection = tmp_path / "selection.json"
    selection.write_text(json.dumps({"accepted_blocks": [0]}))
    kwargs = dict(anchor_root=anchor, candidate_root=candidate, selection_path=selection,
                  output_root=tmp_path / "output", manifest_path=tmp_path / "manifest.json")
    with pytest.raises(ValueError, match="cannot be represented"):
        compose_checkpoint(**kwargs)
    assert not kwargs["output_root"].exists()
    result = compose_checkpoint(**kwargs, output_packing_format="auto_round")
    for layer, expected in ((0, 0), (1, 4)):
        name = f"model.layers.{layer}.self_attn.q_proj.qzeros"
        codes = _unpack_zero_codes(_read(kwargs["output_root"], name), bits=3, out_features=32)
        assert torch.all(codes == expected)
    assert result["packing_bridge"]["converted_qzeros"] == 1
    for filename in ("config.json", "quantization_config.json"):
        payload = json.loads((kwargs["output_root"] / filename).read_text())
        config = payload.get("quantization_config", payload)
        assert config["packing_format"] == "auto_round"
        assert config["sym"] is False


def test_unrepresentable_real_zero_is_rejected_instead_of_wrapping() -> None:
    packed = _pack_zero_codes(torch.full((1, 32), 7), bits=3, packed_words=3)
    with pytest.raises(ValueError, match="cannot be represented"):
        _convert_qzeros(packed, bits=3, out_features=32, source_offset=1, target_offset=0)
