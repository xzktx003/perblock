import pytest

from research_propagation.run_reachable_candidate_pilot import validate_frozen_probe


def valid_probe():
    return {
        "method": "QRCA-gradient-agreement-v1",
        "selected_blocks": [3, 1],
        "configuration": {"selected_count": 2},
        "candidate_input": None,
        "validation_or_test_input": None,
        "audit": {"optimizer_updates_executed": 0, "model_checkpoint_written": False},
    }


def test_validate_frozen_probe_returns_sorted_scope():
    assert validate_frozen_probe(valid_probe()) == [1, 3]


def test_validate_frozen_probe_accepts_exact_signsgd_variant():
    probe = valid_probe()
    probe["method"] = "QRCA-exact-signsgd-reachable-agreement-v3"
    assert validate_frozen_probe(probe) == [1, 3]


def test_validate_frozen_probe_accepts_transported_rauba():
    probe = valid_probe()
    probe["method"] = "RAUBA-transported-reachability-v6"
    assert validate_frozen_probe(probe) == [1, 3]


@pytest.mark.parametrize("method", [
    "QRCA-exact-l2-reachable-agreement-v2",
    "RAUBA-upper-bound-core-reachable-exception-v5",
])
def test_validate_frozen_probe_accepts_l2_and_rauba_variants(method):
    probe = valid_probe()
    probe["method"] = method
    probe["audit"]["ephemeral_quantizer_updates_executed"] = 0
    assert validate_frozen_probe(probe) == [1, 3]


@pytest.mark.parametrize("mutation", [
    lambda p: p.update(candidate_input="candidate"),
    lambda p: p["audit"].update(optimizer_updates_executed=1),
    lambda p: p.update(selected_blocks=[1, 1]),
])
def test_validate_frozen_probe_rejects_leakage_updates_and_duplicates(mutation):
    probe = valid_probe()
    mutation(probe)
    with pytest.raises(ValueError):
        validate_frozen_probe(probe)
