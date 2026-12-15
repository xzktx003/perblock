"""Sampled DCEP-Lite prior over packed W3 coordinates.

This module is a CPU-only sketch variant of :mod:`dcep_lite_prior`.  It scores
the same legal one-code event quantity, but reads only a deterministic sample
of packed qweight/qzero coordinates per quantized linear module.  The sampled
mean is lifted to the full module total with a Horvitz-Thompson-style uniform
without-replacement estimator, together with an auditable standard error.

The implementation intentionally avoids materialising full ``[out, in]`` code
or dequantized-weight tensors.  It extracts sampled 3-bit stored codes directly
from little-endian GPTQ/AutoRound int32 packing.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Any, Mapping, Sequence

import torch


UINT32_MASK = 0xFFFFFFFF


@dataclass(frozen=True)
class DcepSketchModuleScore:
    """Auditable sketch estimate for one qlinear module."""

    module: str
    shape: tuple[int, int]
    sample_size: int
    population_size: int
    estimate: float
    standard_error: float
    lower_confidence_bound: float
    upper_confidence_bound: float
    sampled_signed_event_gain: float
    sampled_reachable_events: int
    sampled_blocked_events: int
    sampled_potential_events: int
    sampled_positive_reachable_events: int
    sampled_negative_reachable_events: int
    stored_code_min: int
    stored_code_max: int
    qzero_min: float
    qzero_max: float
    scale_abs_mean_sample: float
    cost: Mapping[str, Any]
    event_signature: tuple[float, ...] = ()
    # Directional event mass is kept separate from the signed estimator.  The
    # original DCEP score can cancel beneficial and harmful reachable events;
    # these train-only summaries let a selector test that failure mode without
    # materializing a candidate block.
    sampled_positive_event_gain: float = 0.0
    sampled_negative_event_gain: float = 0.0
    sampled_absolute_event_gain: float = 0.0


@dataclass(frozen=True)
class DcepSketchBlockScore:
    """Block-level aggregation of independent module sketches."""

    block: int
    score: float
    standard_error: float
    lower_confidence_bound: float
    upper_confidence_bound: float
    sampled_reachable_events: int
    sampled_potential_events: int
    population_size: int
    sample_size: int
    cost: Mapping[str, Any]
    modules: tuple[Mapping[str, Any], ...]
    event_signature: tuple[float, ...] = ()
    positive_event_gain: float = 0.0
    negative_event_gain: float = 0.0
    absolute_event_gain: float = 0.0
    positive_event_estimate: float = 0.0
    negative_event_estimate: float = 0.0
    absolute_event_estimate: float = 0.0


def _as_int_tensor(value: Any, *, name: str) -> torch.Tensor:
    tensor = torch.as_tensor(value)
    if tensor.dtype == torch.bool or tensor.is_floating_point() or tensor.is_complex():
        raise ValueError(f"{name} must use an integer dtype")
    if tensor.numel() == 0:
        raise ValueError(f"{name} must be non-empty")
    return tensor.to(torch.int64)


def _as_float_tensor(value: Any, *, name: str) -> torch.Tensor:
    tensor = torch.as_tensor(value, dtype=torch.float32)
    if tensor.numel() == 0 or not torch.isfinite(tensor).all():
        raise ValueError(f"{name} must be finite and non-empty")
    return tensor


def _stable_u64(*parts: object) -> int:
    payload = "|".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little", signed=False)


def deterministic_coordinate_sample(
    *,
    rows: int,
    cols: int,
    sample_size: int,
    hash_seed: int,
    namespace: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return deterministic uniform coordinates without constructing ``rows*cols``.

    The sample is a modular stream ``start + i * stride (mod N)`` with a stride
    made coprime to ``N``.  Therefore the first ``M`` positions are unique, and
    when ``M == N`` the stream is an exact permutation of the whole population.
    """

    if rows <= 0 or cols <= 0:
        raise ValueError("rows and cols must be positive")
    if isinstance(sample_size, bool) or sample_size <= 0:
        raise ValueError("sample_size must be a positive integer")
    total = int(rows) * int(cols)
    take = min(int(sample_size), total)
    seed = _stable_u64(int(hash_seed), namespace, rows, cols, sample_size)
    start = seed % total
    if total == 1:
        linear = torch.zeros(1, dtype=torch.int64)
    elif take == total:
        stride = (seed >> 17) % total
        stride = int(stride) | 1
        while math.gcd(stride, total) != 1:
            stride = (stride + 2) % total
            if stride == 0:
                stride = 1
        linear = (torch.arange(total, dtype=torch.int64) * stride + start).remainder(total)
    else:
        stride = (seed >> 17) % total
        stride = int(stride) | 1
        while math.gcd(stride, total) != 1:
            stride = (stride + 2) % total
            if stride == 0:
                stride = 1
        linear = (torch.arange(take, dtype=torch.int64) * stride + start).remainder(total)
    return linear, torch.div(linear, cols, rounding_mode="floor"), linear.remainder(cols)


def extract_packed_weight_codes(
    qweight: Any,
    *,
    rows: Any,
    cols: Any,
    bits: int = 3,
) -> torch.Tensor:
    """Extract sampled stored W-bit qweight codes from GPTQ little-endian words.

    ``qweight`` is the deployed AutoGPTQ/AutoRound layout with shape
    ``[packed_input_words, output_rows]``.  ``rows`` are output-channel indices
    and ``cols`` are input-channel indices in the logical weight matrix.
    """

    packed = torch.as_tensor(qweight)
    if packed.dtype == torch.bool or packed.is_floating_point() or packed.is_complex():
        raise ValueError("qweight must use an integer dtype")
    if packed.numel() == 0:
        raise ValueError("qweight must be non-empty")
    if packed.ndim != 2:
        raise ValueError("qweight must be rank-2")
    if bits <= 0 or bits > 8:
        raise ValueError("bits must be in [1, 8]")
    row_index = _as_int_tensor(rows, name="rows").reshape(-1)
    col_index = _as_int_tensor(cols, name="cols").reshape(-1)
    if row_index.numel() != col_index.numel():
        raise ValueError("rows and cols must have equal length")
    if bool((row_index < 0).any() or (row_index >= packed.shape[1]).any()):
        raise ValueError("row index outside qweight output dimension")
    max_cols = packed.shape[0] * 32 // bits
    if bool((col_index < 0).any() or (col_index >= max_cols).any()):
        raise ValueError("col index outside packed qweight input capacity")

    bit_positions = col_index * bits
    word_indices = torch.div(bit_positions, 32, rounding_mode="floor")
    shifts = bit_positions.remainder(32)
    gather_device = packed.device
    word_indices = word_indices.to(gather_device)
    row_index = row_index.to(gather_device)
    shifts = shifts.to(gather_device)
    words = packed[word_indices, row_index].to(torch.int64).bitwise_and(UINT32_MASK)
    mask = (1 << bits) - 1
    codes = torch.bitwise_right_shift(words, shifts).bitwise_and(mask)
    crosses = shifts + bits > 32
    if bool(crosses.any()):
        next_words = word_indices[crosses] + 1
        if bool((next_words >= packed.shape[0]).any()):
            raise ValueError("cross-word weight code exceeds qweight shape")
        high_words = packed[next_words.to(gather_device), row_index[crosses]].to(torch.int64)
        high = torch.bitwise_left_shift(high_words.bitwise_and(UINT32_MASK), 32 - shifts[crosses])
        codes[crosses] = torch.bitwise_or(codes[crosses], high).bitwise_and(mask)
    return codes.to(torch.int64)


def extract_packed_zero_codes(
    qzeros: Any,
    *,
    groups: Any,
    rows: Any,
    bits: int = 3,
    zero_offset: int = 0,
) -> torch.Tensor:
    """Extract sampled per-group zero codes from packed qzeros.

    ``qzeros`` follows the repository's canonical layout ``[input_groups,
    packed_output_words]``.  ``zero_offset`` should be set by the real runner
    according to the checkpoint backend when raw codes store zero-minus-one.
    """

    packed = torch.as_tensor(qzeros)
    if packed.dtype == torch.bool or packed.is_floating_point() or packed.is_complex():
        raise ValueError("qzeros must use an integer dtype")
    if packed.numel() == 0:
        raise ValueError("qzeros must be non-empty")
    if packed.ndim != 2:
        raise ValueError("qzeros must be rank-2")
    group_index = _as_int_tensor(groups, name="groups").reshape(-1)
    row_index = _as_int_tensor(rows, name="rows").reshape(-1)
    if group_index.numel() != row_index.numel():
        raise ValueError("groups and rows must have equal length")
    if bool((group_index < 0).any() or (group_index >= packed.shape[0]).any()):
        raise ValueError("group index outside qzeros dimension")
    bit_positions = row_index * bits
    word_indices = torch.div(bit_positions, 32, rounding_mode="floor")
    shifts = bit_positions.remainder(32)
    if bool((word_indices < 0).any() or (word_indices >= packed.shape[1]).any()):
        raise ValueError("row index outside packed qzeros output capacity")
    gather_device = packed.device
    group_index = group_index.to(gather_device)
    word_indices = word_indices.to(gather_device)
    shifts = shifts.to(gather_device)
    words = packed[group_index, word_indices].to(torch.int64).bitwise_and(UINT32_MASK)
    mask = (1 << bits) - 1
    codes = torch.bitwise_right_shift(words, shifts).bitwise_and(mask)
    crosses = shifts + bits > 32
    if bool(crosses.any()):
        next_words = word_indices[crosses] + 1
        if bool((next_words >= packed.shape[1]).any()):
            raise ValueError("cross-word zero code exceeds qzeros shape")
        high_words = packed[group_index[crosses], next_words.to(gather_device)].to(torch.int64)
        high = torch.bitwise_left_shift(high_words.bitwise_and(UINT32_MASK), 32 - shifts[crosses])
        codes[crosses] = torch.bitwise_or(codes[crosses], high).bitwise_and(mask)
    return codes.to(torch.float32) + float(zero_offset)


def gather_group_scales(scales: Any, *, groups: Any, rows: Any) -> torch.Tensor:
    """Gather scales in either ``[groups, out]`` or ``[out, groups]`` layout."""

    scale = _as_float_tensor(scales, name="scales")
    if scale.ndim != 2:
        raise ValueError("scales must be rank-2")
    group_index = _as_int_tensor(groups, name="groups").reshape(-1)
    row_index = _as_int_tensor(rows, name="rows").reshape(-1)
    if group_index.numel() != row_index.numel():
        raise ValueError("groups and rows must have equal length")
    if bool((group_index < 0).any() or (row_index < 0).any()):
        raise ValueError("negative scale index")
    if int(group_index.max().item()) < scale.shape[0] and int(row_index.max().item()) < scale.shape[1]:
        group_index = group_index.to(scale.device)
        row_index = row_index.to(scale.device)
        return scale[group_index, row_index].float()
    if int(row_index.max().item()) < scale.shape[0] and int(group_index.max().item()) < scale.shape[1]:
        group_index = group_index.to(scale.device)
        row_index = row_index.to(scale.device)
        return scale[row_index, group_index].float()
    raise ValueError("scales shape is incompatible with sampled rows/groups")


def _sample_standard_error(values: torch.Tensor, *, population_size: int) -> float:
    count = int(values.numel())
    if count <= 1 or count >= population_size:
        return 0.0
    sample_var = values.double().var(unbiased=True)
    finite_population = 1.0 - (count / float(population_size))
    return float(population_size * math.sqrt(max(finite_population, 0.0) * float(sample_var) / count))


def _event_count_sketch(
    event_gain: torch.Tensor,
    rows: torch.Tensor,
    cols: torch.Tensor,
    *,
    population_size: int,
    module_name: str,
    hash_seed: int,
    dimension: int = 16,
) -> tuple[float, ...]:
    """Build a deterministic low-rank signature from sampled legal events.

    The signature uses the same Horvitz--Thompson weighting as the scalar
    event estimate. It is a train-only set-selection feature; the original
    score and confidence bounds are unchanged.
    """

    if dimension <= 0:
        raise ValueError("event signature dimension must be positive")
    if event_gain.numel() == 0:
        return tuple(0.0 for _ in range(dimension))
    seed = int(_stable_u64(hash_seed, module_name, "event_signature") % (2**63 - 1))
    token = rows.to(torch.int64) * 1_000_003 + cols.to(torch.int64) * 97_409 + seed
    token = token ^ (token >> 17)
    token = token ^ (token << 13)
    bins = token.remainder(int(dimension)).to(torch.long)
    signs = ((token.bitwise_right_shift(29).bitwise_and(1) * 2) - 1).to(torch.float32)
    values = event_gain.float() * signs * (float(population_size) / float(event_gain.numel()))
    sketch = torch.zeros(int(dimension), dtype=torch.float32, device=values.device)
    sketch.scatter_add_(0, bins, values)
    return tuple(float(value) for value in sketch.detach().cpu().tolist())


def score_sampled_packed_module(
    *,
    module_name: str,
    qweight: Any,
    qzeros: Any,
    scales: Any,
    source_weight: Any | None,
    activation_summary: Any,
    gradient_summary: Any,
    out_features: int,
    in_features: int,
    sample_size: int = 2048,
    hash_seed: int = 20260922,
    bits: int = 3,
    group_size: int = 128,
    zero_offset: int = 0,
    confidence_z: float = 1.96,
    sampled_rows: Any | None = None,
    sampled_cols: Any | None = None,
    sampled_codes: Any | None = None,
    sampled_zeros: Any | None = None,
    sampled_scales: Any | None = None,
    sampled_source_values: Any | None = None,
) -> DcepSketchModuleScore:
    """Estimate one module's DCEP-Lite event total from sampled packed codes."""

    if out_features <= 0 or in_features <= 0:
        raise ValueError("out_features and in_features must be positive")
    if group_size <= 0:
        raise ValueError("group_size must be positive")
    if bits != 3:
        raise ValueError("DCEP sketch currently targets W3 packed checkpoints")
    sampled_values = (sampled_rows, sampled_cols, sampled_codes, sampled_zeros, sampled_scales)
    if any(value is not None for value in sampled_values) and not all(
        value is not None for value in sampled_values
    ):
        raise ValueError("sampled rows/cols/codes/zeros/scales must be provided together")
    if all(value is not None for value in sampled_values):
        rows = _as_int_tensor(sampled_rows, name="sampled_rows").reshape(-1)
        cols = _as_int_tensor(sampled_cols, name="sampled_cols").reshape(-1)
        codes = _as_int_tensor(sampled_codes, name="sampled_codes").reshape(-1)
        zeros = _as_float_tensor(sampled_zeros, name="sampled_zeros").reshape(-1)
        scale = _as_float_tensor(sampled_scales, name="sampled_scales").reshape(-1)
        if rows.numel() == 0 or any(
            tensor.numel() != rows.numel() for tensor in (cols, codes, zeros, scale)
        ):
            raise ValueError("sampled coordinate/value arrays must be non-empty and aligned")
    else:
        linear, rows, cols = deterministic_coordinate_sample(
            rows=int(out_features),
            cols=int(in_features),
            sample_size=int(sample_size),
            hash_seed=int(hash_seed),
            namespace=module_name,
        )
        del linear
        groups = torch.div(cols, int(group_size), rounding_mode="floor")
        codes = extract_packed_weight_codes(qweight, rows=rows, cols=cols, bits=bits)
        if bool((codes < 0).any() or (codes > 7).any()):
            raise ValueError("packed W3 stored codes must be unsigned 0..7")
        zeros = extract_packed_zero_codes(
            qzeros, groups=groups, rows=rows, bits=bits, zero_offset=int(zero_offset)
        )
        scale = gather_group_scales(scales, groups=groups, rows=rows)
    if bool((scale == 0).any()):
        raise ValueError("sampled scales must be nonzero")

    activation = _as_float_tensor(activation_summary, name="activation_summary").reshape(-1)
    gradient = _as_float_tensor(gradient_summary, name="gradient_summary").reshape(-1)
    if activation.numel() != in_features:
        raise ValueError("activation_summary length must equal in_features")
    if gradient.numel() != out_features:
        raise ValueError("gradient_summary length must equal out_features")
    sample_device = scale.device
    rows_for_summary = rows.to(activation.device)
    cols_for_summary = cols.to(activation.device)
    response = (
        gradient[rows_for_summary].to(sample_device).float()
        * activation[cols_for_summary].to(sample_device).float()
        * scale.float()
    )
    codes = codes.to(sample_device)
    zeros = zeros.to(sample_device)

    if source_weight is None:
        direction = -torch.sign(response).to(torch.int64)
        normalized_need = (response != 0).float()
    else:
        dequant = scale.float() * (codes.float() - zeros.float())
        if sampled_source_values is not None:
            source_sample = _as_float_tensor(
                sampled_source_values, name="sampled_source_values"
            ).reshape(-1)
            if source_sample.numel() != rows.numel():
                raise ValueError("sampled_source_values must match sampled coordinates")
            source_sample = source_sample.to(sample_device).float()
        else:
            source = torch.as_tensor(source_weight)
            if source.numel() == 0 or source.is_complex() or source.dtype == torch.bool:
                raise ValueError("source_weight must be finite real and non-empty")
            if tuple(source.shape) != (out_features, in_features):
                raise ValueError("source_weight shape must be [out_features, in_features]")
            source_rows = rows.to(source.device)
            source_cols = cols.to(source.device)
            source_sample = source[source_rows, source_cols].to(sample_device).float()
        if not torch.isfinite(source_sample).all():
            raise ValueError("sampled source_weight values must be finite")
        target_code_delta = (source_sample - dequant) / scale.float()
        direction = torch.sign(target_code_delta).to(torch.int64)
        normalized_need = target_code_delta.abs().clamp(max=1.0)

    potential = direction != 0
    positive_slack = (7 - codes).clamp_min(0)
    negative_slack = codes.clamp_min(0)
    desired_slack = torch.where(direction > 0, positive_slack, negative_slack)
    legal = potential & (desired_slack > 0)
    boundary_factor = torch.zeros_like(response, dtype=torch.float32)
    boundary_factor[legal] = normalized_need[legal].float() / desired_slack[legal].float()
    event_gain = -direction.float() * response.float() * boundary_factor

    population = int(out_features) * int(in_features)
    sample_count = int(event_gain.numel())
    estimate = float(population * event_gain.double().mean().item())
    se = _sample_standard_error(event_gain, population_size=population)
    ucb = estimate + float(confidence_z) * se
    lcb = estimate - float(confidence_z) * se
    event_signature = _event_count_sketch(
        event_gain,
        rows,
        cols,
        population_size=population,
        module_name=module_name,
        hash_seed=hash_seed,
    )
    positive_event_gain = float(event_gain.clamp_min(0).double().sum().item())
    negative_event_gain = float(event_gain.clamp_max(0).double().sum().item())
    absolute_event_gain = float(event_gain.abs().double().sum().item())
    return DcepSketchModuleScore(
        module=str(module_name),
        shape=(int(out_features), int(in_features)),
        sample_size=sample_count,
        population_size=population,
        estimate=estimate,
        standard_error=se,
        lower_confidence_bound=lcb,
        upper_confidence_bound=ucb,
        sampled_signed_event_gain=float(event_gain.double().sum().item()),
        sampled_reachable_events=int(legal.sum().item()),
        sampled_blocked_events=int((potential & ~legal).sum().item()),
        sampled_potential_events=int(potential.sum().item()),
        sampled_positive_reachable_events=int((legal & (direction > 0)).sum().item()),
        sampled_negative_reachable_events=int((legal & (direction < 0)).sum().item()),
        stored_code_min=int(codes.min().item()),
        stored_code_max=int(codes.max().item()),
        qzero_min=float(zeros.min().item()),
        qzero_max=float(zeros.max().item()),
        scale_abs_mean_sample=float(scale.abs().mean().item()),
        cost={
            "candidate_checkpoints_written": 0,
            "autoround_wrappers_instantiated": 0,
            "vjp_calls": 0,
            "heldout_reads": 0,
            "full_code_tensors_materialized": 0,
            "sampled_coordinates": sample_count,
        },
        event_signature=event_signature,
        sampled_positive_event_gain=positive_event_gain,
        sampled_negative_event_gain=negative_event_gain,
        sampled_absolute_event_gain=absolute_event_gain,
    )


def score_block_from_module_sketches(
    block: int,
    module_scores: Sequence[DcepSketchModuleScore],
    *,
    confidence_z: float = 1.96,
) -> DcepSketchBlockScore:
    """Aggregate module sketches assuming independent module samples."""

    if int(block) < 0 or isinstance(block, bool):
        raise ValueError("block must be non-negative")
    if not module_scores:
        raise ValueError("module_scores must be non-empty")
    score = float(sum(row.estimate for row in module_scores))
    variance = float(sum(row.standard_error**2 for row in module_scores))
    se = math.sqrt(variance)
    lcb = score - float(confidence_z) * se
    signature_dim = max((len(row.event_signature) for row in module_scores), default=0)
    signature = [0.0] * signature_dim
    if signature_dim:
        for row in module_scores:
            if len(row.event_signature) != signature_dim:
                raise ValueError("module event signatures must have one dimension")
            for index, value in enumerate(row.event_signature):
                signature[index] += float(value)
        norm = math.sqrt(sum(value * value for value in signature))
        if norm > 0.0:
            signature = [value / norm for value in signature]
    return DcepSketchBlockScore(
        block=int(block),
        score=score,
        standard_error=se,
        lower_confidence_bound=lcb,
        upper_confidence_bound=score + float(confidence_z) * se,
        sampled_reachable_events=sum(row.sampled_reachable_events for row in module_scores),
        sampled_potential_events=sum(row.sampled_potential_events for row in module_scores),
        population_size=sum(row.population_size for row in module_scores),
        sample_size=sum(row.sample_size for row in module_scores),
        cost={
            "candidate_checkpoints_written": 0,
            "autoround_wrappers_instantiated": 0,
            "vjp_calls": 0,
            "heldout_reads": 0,
            "full_code_tensors_materialized": 0,
            "sampled_coordinates": sum(row.sample_size for row in module_scores),
        },
        modules=tuple(row.__dict__ for row in module_scores),
        event_signature=tuple(signature),
        positive_event_gain=float(sum(row.sampled_positive_event_gain for row in module_scores)),
        negative_event_gain=float(sum(row.sampled_negative_event_gain for row in module_scores)),
        absolute_event_gain=float(sum(row.sampled_absolute_event_gain for row in module_scores)),
        positive_event_estimate=float(
            sum(row.sampled_positive_event_gain * row.population_size / row.sample_size for row in module_scores)
        ),
        negative_event_estimate=float(
            sum(row.sampled_negative_event_gain * row.population_size / row.sample_size for row in module_scores)
        ),
        absolute_event_estimate=float(
            sum(row.sampled_absolute_event_gain * row.population_size / row.sample_size for row in module_scores)
        ),
    )


def rank_blocks_from_sketches(
    block_scores: Sequence[DcepSketchBlockScore],
    *,
    top_k: int,
    rank_by: str = "lower_confidence_bound",
) -> dict[str, Any]:
    """Return a deterministic block shortlist from precomputed sketches."""

    if rank_by not in {"score", "lower_confidence_bound", "upper_confidence_bound"}:
        raise ValueError(
            "rank_by must be 'score', 'lower_confidence_bound', or 'upper_confidence_bound'"
        )
    if isinstance(top_k, bool) or top_k <= 0 or top_k > len(block_scores):
        raise ValueError("top_k must be in [1, number of blocks]")
    ranked = sorted(block_scores, key=lambda row: (-float(getattr(row, rank_by)), row.block))
    return {
        "method": "DCEP-Sketch-packed-prior",
        "rank_by": rank_by,
        "top_k": int(top_k),
        "selected_blocks": [row.block for row in ranked[:top_k]],
        "scores": [row.__dict__ for row in ranked],
        "cost": {
            "candidate_checkpoints_written": 0,
            "autoround_wrappers_instantiated": 0,
            "vjp_calls": 0,
            "heldout_reads": 0,
            "full_code_tensors_materialized": 0,
            "sampled_coordinates": sum(row.sample_size for row in block_scores),
            "scored_blocks": len(block_scores),
        },
    }
