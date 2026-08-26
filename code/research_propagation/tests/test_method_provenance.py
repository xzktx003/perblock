import pytest

from research_propagation.method_provenance import resolve_effective_method_components


def test_alg_ext_loq_retains_imatrix_wrapper_but_uses_routed_objective() -> None:
    components = resolve_effective_method_components(
        mode="loq", enable_alg_ext=True, qdq_displacement_budget=0.1
    )
    assert components.initializer == "activation_imatrix_scale_search"
    assert components.wrapper == "autoround_wrapper_v2"
    assert components.objective == "middle_huber_terminal_band_rkl_fkl"
    assert components.deployment_constraint == "anchor_error_normalized_post_qdq_displacement"
    assert components.extension_loss_overridden is True


def test_alg_ext_mse_is_base_mse_not_extension_trimmed_mse() -> None:
    components = resolve_effective_method_components(
        mode="mse", enable_alg_ext=True, qdq_displacement_budget=None
    )
    assert components.objective == "base_hidden_state_mse"
    assert components.extension_loss_overridden is True


def test_standard_arm_has_no_extension_override() -> None:
    components = resolve_effective_method_components(
        mode="mse", enable_alg_ext=False, qdq_displacement_budget=None
    )
    assert components.initializer == "standard_autoround_scale_initialization"
    assert components.extension_loss_overridden is False


def test_mutually_exclusive_deployment_constraints() -> None:
    with pytest.raises(ValueError, match="mutually exclusive"):
        resolve_effective_method_components(
            mode="loq",
            enable_alg_ext=True,
            qdq_displacement_budget=0.1,
            code_flip_budget=0.01,
        )


def test_risk_credit_constraint_is_reported() -> None:
    components = resolve_effective_method_components(
        mode="loq",
        enable_alg_ext=True,
        qdq_displacement_budget=None,
        risk_credit_budget=0.002,
    )
    assert components.deployment_constraint == "reconstruction_risk_credit_post_qdq_excess"


def test_dual_certificate_constraint_is_reported() -> None:
    components = resolve_effective_method_components(
        mode="loq",
        enable_alg_ext=True,
        qdq_displacement_budget=0.1,
        risk_credit_budget=0.002,
    )
    assert components.deployment_constraint == "dual_qdq_movement_and_reconstruction_risk_credit"


def test_middle_consumer_projection_is_reported_in_objective() -> None:
    components = resolve_effective_method_components(
        mode="loq",
        enable_alg_ext=True,
        qdq_displacement_budget=0.1,
        middle_consumer_projection=True,
    )
    assert components.objective == "middle_logit_lens_projected_huber_terminal_band_rkl_fkl"
