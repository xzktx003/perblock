from pathlib import Path
from types import SimpleNamespace

from public_baselines.run_d2quant_baseline import (
    _official_args,
    _select_primary_metric,
)


def test_primary_metric_policy_matches_repository_protocol() -> None:
    assert _select_primary_metric(
        "arc_challenge", {"acc,none": 0.4, "acc_norm,none": 0.5}
    ) == "acc_norm,none"
    assert _select_primary_metric(
        "piqa", {"acc,none": 0.6, "acc_norm,none": 0.7}
    ) == "acc,none"


def test_official_args_freeze_the_paper_configuration() -> None:
    args = SimpleNamespace(
        model=Path("Qwen3-4B-Instruct-2507"),
        bits=3,
        group_size=128,
        num_samples=128,
        num_iters=15,
        seed=42,
    )
    official = _official_args(args)
    assert official.backend == "gptaq"
    assert official.dsq and official.dac
    assert official.rotate and official.groupwise_rot
    assert official.w_asym
    assert official.cal_dataset == "wikitext2"
