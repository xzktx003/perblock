from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

MODULE_ROOT = Path(__file__).resolve().parents[1]
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))

from anchor_code_repair import pack_weight_codes  # noqa: E402
from compose_gptq_blocks import _pack_zero_codes  # noqa: E402
from validate_pcqr_real_packed_identity import run_gate  # noqa: E402


def test_real_packed_identity_gate_on_tiny_cpu_checkpoint(tmp_path: Path):
    modules = (
        "model.layers.0.self_attn.q_proj",
        "model.layers.1.self_attn.o_proj",
        "model.layers.2.mlp.down_proj",
    )
    weight_map = {}
    shard_payloads: dict[str, dict[str, torch.Tensor]] = {"model-00001-of-00002.safetensors": {}, "model-00002-of-00002.safetensors": {}}
    for idx, module in enumerate(modules):
        shard = "model-00001-of-00002.safetensors" if idx == 0 else "model-00002-of-00002.safetensors"
        codes = (torch.arange(32 * 128, dtype=torch.int64).reshape(32, 128) + idx).remainder(8)
        qweight = pack_weight_codes(codes)
        raw_zero_codes = torch.full((1, 32), 2, dtype=torch.int64)
        qzeros = _pack_zero_codes(raw_zero_codes, bits=3, packed_words=3)
        scales = torch.full((1, 32), 0.5 + 0.125 * idx, dtype=torch.float16)
        for suffix, tensor in {"qweight": qweight, "qzeros": qzeros, "scales": scales}.items():
            name = f"{module}.{suffix}"
            weight_map[name] = shard
            shard_payloads[shard][name] = tensor
    for shard, payload in shard_payloads.items():
        save_file(payload, tmp_path / shard)
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}, indent=2),
        encoding="utf-8",
    )

    out_dir = tmp_path / "result"
    result = run_gate(tmp_path, out_dir, modules=modules)
    assert result["status"] == "pass"
    assert result["cuda_used"] is False
    assert result["model_loaded"] is False
    assert (out_dir / "result.json").is_file()
    assert all(row["unpack_repack_qweight_byte_exact"] for row in result["modules"])
    assert all(row["hard_weight_independent_bf16_equal"] for row in result["modules"])
    assert result["pre_post_hashes_equal"] is True
    assert all(row["scales_finite_nonzero"] for row in result["modules"])
    assert all(row["theta0_scale_signs_preserved"] for row in result["modules"])
    assert all(row["scales_zero_count"] == 0 for row in result["modules"])

    try:
        run_gate(tmp_path, out_dir, modules=modules)
    except FileExistsError:
        pass
    else:
        raise AssertionError("run_gate must not overwrite an existing output directory")
