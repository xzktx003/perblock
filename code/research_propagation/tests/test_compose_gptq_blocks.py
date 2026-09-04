from __future__ import annotations

import json
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file
import torch

from research_propagation.compose_gptq_blocks import compose_checkpoint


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
    index = json.loads((root / "model.safetensors.index.json").read_text())
    with safe_open(root / index["weight_map"][name], framework="pt", device="cpu") as handle:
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
