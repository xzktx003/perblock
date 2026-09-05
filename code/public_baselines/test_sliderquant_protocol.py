from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parent


def _load(name: str) -> dict:
    return yaml.safe_load((ROOT / name).read_text(encoding="utf-8"))


def test_formal_config_matches_paper_training_protocol() -> None:
    config = _load("sliderquant_qwen3_4b_w3_formal_20260905.yaml")

    assert config["wbits"] == 3
    assert config["abits"] == 16
    assert config["group_size"] == 128
    assert config["nsamples"] == 128
    assert config["seqlen"] == 2048
    assert config["batch_size"] == 1
    assert config["epochs"] == 20
    assert config["lora_rank"] == 4
    assert config["lora_lr"] == 1e-4
    assert config["scale_lr"] == 1e-3
    assert config["use_lr_scheduler"] is True
    assert config["quant_rate_list"] == [0.5, 1.0]


def test_smoke_config_stays_a_small_noncompetitive_gate() -> None:
    config = _load("sliderquant_qwen3_06b_w3_smoke_20260905.yaml")

    assert config["nsamples"] == 2
    assert config["epochs"] == 2
    assert config["seqlen"] == 2048
    assert config["wbits"] == 3
    assert config["scale_lr"] == 0.0
