from __future__ import annotations

import json
from pathlib import Path

import pytest

from opqdq_pilot_utils import (
    OPQDQPilotConfig,
    build_provenance,
    build_sparse_layer_config,
    dataset_path,
    make_dataset_record,
    parse_visible_devices,
    require_single_visible_gpu,
    training_output_dir,
    validate_pilot_config,
    write_jsonl,
)


def test_single_gpu_parser_rejects_multi_gpu() -> None:
    assert parse_visible_devices("0") == ["0"]
    assert parse_visible_devices("0, 3") == ["0", "3"]
    assert parse_visible_devices("-1") == []
    assert require_single_visible_gpu({"CUDA_VISIBLE_DEVICES": "7"}) == "7"
    with pytest.raises(ValueError, match="exactly one visible GPU"):
        require_single_visible_gpu({"CUDA_VISIBLE_DEVICES": "0,1"})


def test_config_freezes_first_pilot_protocol() -> None:
    validate_pilot_config(OPQDQPilotConfig())
    with pytest.raises(ValueError, match="block 28"):
        validate_pilot_config(OPQDQPilotConfig(block=27))
    with pytest.raises(ValueError, match="8 optimizer steps"):
        validate_pilot_config(OPQDQPilotConfig(iters=16))
    with pytest.raises(ValueError, match="W3/G128"):
        validate_pilot_config(OPQDQPilotConfig(bits=4))


def test_dataset_record_and_jsonl_are_autoround_local_compatible(tmp_path: Path) -> None:
    row = make_dataset_record(
        sample_id=3,
        arm="policy",
        prompt_text="hello ",
        continuation_text="world",
        prompt_token_count=2,
        continuation_token_count=1,
    )
    assert row["text"] == "hello world"
    assert row["source_split"] == "wikitext-2-raw-v1/train"

    target = tmp_path / "data.jsonl"
    assert write_jsonl(target, [row]) == 1
    restored = json.loads(target.read_text(encoding="utf-8"))
    assert restored["arm"] == "policy"
    assert restored["text"] == "hello world"


def test_sparse_scope_selects_only_one_w3_block() -> None:
    sparse = build_sparse_layer_config(block=28, depth=32, model_type="llama", bits=3)
    assert sparse["to_quant_block_names"] == [["model.layers.28"]]
    layer_config = sparse["layer_config"]
    w3_layers = [name for name, item in layer_config.items() if item.get("bits") == 3]
    w16_layers = [name for name, item in layer_config.items() if item.get("bits") == 16]
    assert len(w3_layers) == 7
    assert all(name.startswith("model.layers.28.") for name in w3_layers)
    assert "lm_head" in layer_config
    assert len(w16_layers) == 32 * 7 - 7 + 1


def test_paths_and_provenance_mark_offline_policy_pilot(tmp_path: Path) -> None:
    cfg = OPQDQPilotConfig(output_root=str(tmp_path))
    assert dataset_path(cfg.output_root, "policy").name == "policy_wikitext_train_prompts.jsonl"
    assert training_output_dir(cfg.output_root, "static").name.endswith("autoround_w3g128")

    provenance = build_provenance(
        config=cfg,
        arm="policy",
        data_file=dataset_path(cfg.output_root, "policy"),
        output_dir=training_output_dir(cfg.output_root, "policy"),
        visible_gpu="0",
        row_count=cfg.nsamples,
    )
    assert provenance["status"] == "development_pilot_not_sota_claim"
    assert provenance["policy_is_offline_rollout_cache"] is True
    assert provenance["not_claimed_as_live_online_policy_training"] is True
    assert provenance["trainable_scope"] == "autoround_rounding_clipping_scale_only"
