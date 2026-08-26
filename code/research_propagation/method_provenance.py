"""Resolve the effective components of the quantizer-optimization runner.

AutoRound's algorithm extension changes both wrapper/initialization behavior
and installs an instance-local loss.  The QDQ-Trust runner intentionally
rebinds the loss after construction, so experiment metadata must distinguish
the retained initializer from the overridden extension loss.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class EffectiveMethodComponents:
    initializer: str
    wrapper: str
    objective: str
    deployment_constraint: str
    extension_loss_overridden: bool
    original_weights_frozen: bool = True
    trainable_scope: str = "rounding_clipping_scale_only"

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def resolve_effective_method_components(
    *,
    mode: str,
    enable_alg_ext: bool,
    qdq_displacement_budget: float | None,
    code_flip_budget: float | None = None,
    risk_credit_budget: float | None = None,
    middle_consumer_projection: bool = False,
) -> EffectiveMethodComponents:
    """Return the components that actually execute after runner patching."""
    supported_modes = {"mse", "loq", "projected_output", "projected"}
    if mode not in supported_modes:
        raise ValueError(f"unsupported mode: {mode!r}")
    if code_flip_budget is not None and (
        qdq_displacement_budget is not None or risk_credit_budget is not None
    ):
        raise ValueError("deployment constraints are mutually exclusive")

    if enable_alg_ext:
        initializer = "activation_imatrix_scale_search"
        wrapper = "autoround_wrapper_v2"
    else:
        initializer = "standard_autoround_scale_initialization"
        wrapper = "standard_autoround_wrapper"

    objectives = {
        "mse": "base_hidden_state_mse",
        "loq": "middle_huber_terminal_band_rkl_fkl",
        "projected_output": "output_space_projected_consumer_loss",
        "projected": "quantizer_parameter_projected_consumer_loss",
    }
    if middle_consumer_projection:
        if mode == "mse":
            raise ValueError("middle consumer projection is incompatible with mse mode")
        objectives[mode] = "middle_logit_lens_projected_huber_terminal_band_rkl_fkl"
    if qdq_displacement_budget is not None and risk_credit_budget is not None:
        constraint = "dual_qdq_movement_and_reconstruction_risk_credit"
    elif qdq_displacement_budget is not None:
        constraint = "anchor_error_normalized_post_qdq_displacement"
    elif code_flip_budget is not None:
        constraint = "sampled_symmetric_code_flip_rate"
    elif risk_credit_budget is not None:
        constraint = "reconstruction_risk_credit_post_qdq_excess"
    else:
        constraint = "none"

    return EffectiveMethodComponents(
        initializer=initializer,
        wrapper=wrapper,
        objective=objectives[mode],
        deployment_constraint=constraint,
        # install_patch() rebinds compressor._get_loss after AutoRound has
        # installed _get_loss_ext.  This is true for every runner mode,
        # including the audited MSE arm.
        extension_loss_overridden=enable_alg_ext,
    )
