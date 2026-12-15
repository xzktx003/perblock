from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from research_propagation.fqss_tcap_recall_screen import (  # noqa: E402
    QDQ_DISPLACEMENT_RATIO,
    SCHEMA_VERSION,
    aggregate_fqss_fold_scores,
    build_result_payload,
    cpu_preflight,
    capture_anchor_contexts_and_cotangents,
    linearized_nll_gain,
    rank_fqss_rows,
    topk_overlap_report,
    validate_same_context_and_projection,
)


class _TinyDecoderLayer(torch.nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.proj = torch.nn.Linear(width, width, bias=False)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return hidden + torch.tanh(self.proj(hidden))


class _TinyCore(torch.nn.Module):
    def __init__(self, width: int, depth: int) -> None:
        super().__init__()
        self.layers = torch.nn.ModuleList([_TinyDecoderLayer(width) for _ in range(depth)])
        self.norm = torch.nn.LayerNorm(width)


class _TinyCausalLM(torch.nn.Module):
    def __init__(self, vocab_size: int = 11, width: int = 5, depth: int = 3) -> None:
        super().__init__()
        self.model = _TinyCore(width, depth)
        self.embedding = torch.nn.Embedding(vocab_size, width)
        self.lm_head = torch.nn.Linear(width, vocab_size, bias=False)

    def get_input_embeddings(self) -> torch.nn.Module:
        return self.embedding

    def forward(
        self,
        *,
        input_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool = False,
    ):
        del use_cache
        hidden = inputs_embeds if inputs_embeds is not None else self.embedding(input_ids)
        for layer in self.model.layers:
            hidden = layer(hidden)
        return type("TinyOutput", (), {"logits": self.lm_head(self.model.norm(hidden))})()


def _qdq_row(ratio: float = 0.05) -> dict[str, float | bool | int]:
    return {
        "alpha": 1.0,
        "candidate_ratio": ratio,
        "projected_ratio": ratio,
        "sampled_weights": 128,
        "projected": False,
    }


def _context(fold: int = 0) -> dict[str, str | int]:
    return {
        "fold": fold,
        "block": 8,
        "task_input_sha256": f"tokens-{fold}",
        "anchor_boundary_input_sha256": f"boundary-{fold}",
        "anchor_output_sha256": f"hidden-{fold}",
        "cotangent_sha256": f"grad-{fold}",
    }


def test_linearized_gain_is_negative_cotangent_dot_delta() -> None:
    cotangent = torch.tensor([[2.0, -3.0]])
    anchor = torch.tensor([[1.0, 1.0]])
    candidate = torch.tensor([[4.0, -1.0]])
    assert linearized_nll_gain(cotangent, anchor, candidate) == pytest.approx(-12.0)


def test_anchor_capture_returns_fold_aligned_hidden_inputs_outputs_and_cotangents() -> None:
    model = _TinyCausalLM().eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    token_ids = torch.tensor([[1, 2, 3, 4]])

    anchor_nll, records = capture_anchor_contexts_and_cotangents(model, token_ids)

    assert anchor_nll > 0.0
    assert set(records) == {0, 1, 2}
    for block, record in records.items():
        assert record["args"][0].shape == record["output"].shape == record["cotangent"].shape
        assert len(record["anchor_boundary_input_sha256"]) == 64
        assert len(record["output_sha256"]) == 64
        assert record["anchor_output_sha256"] == record["output_sha256"]
        assert len(record["cotangent_sha256"]) == 64
        assert torch.isfinite(record["cotangent"]).all()
        context = {
            "fold": 0,
            "block": block,
            "task_input_sha256": "tokens",
            "anchor_boundary_input_sha256": record["anchor_boundary_input_sha256"],
            "anchor_output_sha256": record["output_sha256"],
            "cotangent_sha256": record["cotangent_sha256"],
        }
        validate_same_context_and_projection(
            cotangent=record["cotangent"],
            anchor_hidden=record["output"],
            candidate_hidden=record["output"],
            qdq_rows=[_qdq_row()],
            anchor_context=context,
            candidate_context=dict(context),
        )


def test_fold_aggregation_uses_mean_minus_unbiased_standard_error() -> None:
    rows = {
        0: [{"fold": i, "linearized_nll_gain": value, "qdq_projection_calls": 7} for i, value in enumerate([1.0, 1.0, 1.0, 1.0])],
        1: [{"fold": i, "linearized_nll_gain": value, "qdq_projection_calls": 7} for i, value in enumerate([3.0, -1.0, 3.0, -1.0])],
    }
    summary = aggregate_fqss_fold_scores(rows)
    by_block = {row["block"]: row for row in summary}
    assert by_block[0]["linearized_nll_gain"] == pytest.approx(1.0)
    # mean=1, unbiased variance=16/3, SE=sqrt((16/3)/4)=sqrt(4/3)
    assert by_block[1]["linearized_nll_gain"] == pytest.approx(1.0 - (4.0 / 3.0) ** 0.5)
    ranked, selected = rank_fqss_rows(summary, selected_count=8)
    assert [row["block"] for row in ranked] == [0, 1]
    assert selected == [0, 1]
    with pytest.raises(ValueError, match="K=8"):
        rank_fqss_rows(summary, selected_count=1)


def test_topk_overlap_reports_frozen_tcap_synth_recall() -> None:
    report = topk_overlap_report([0, 8, 2, 29, 4, 5, 6, 7], topk_values=[4, 8])
    assert report[0]["hits"] == [8, 29]
    assert report[0]["recall"] == pytest.approx(0.5)
    assert report[1]["hit_count"] == 2


def test_context_and_projection_guard_rejects_wrong_context_or_unprojected_rows() -> None:
    cotangent = torch.ones(1, 2, 3)
    anchor = torch.zeros(1, 2, 3)
    candidate = torch.ones(1, 2, 3)
    validate_same_context_and_projection(
        cotangent=cotangent,
        anchor_hidden=anchor,
        candidate_hidden=candidate,
        qdq_rows=[_qdq_row()],
        anchor_context=_context(),
        candidate_context=_context(),
    )
    with pytest.raises(ValueError, match="exact anchor"):
        validate_same_context_and_projection(
            cotangent=cotangent,
            anchor_hidden=anchor,
            candidate_hidden=torch.ones(1, 1, 3),
            qdq_rows=[_qdq_row()],
            anchor_context=_context(),
            candidate_context=_context(),
        )
    with pytest.raises(ValueError, match="at least one QDQ"):
        validate_same_context_and_projection(
            cotangent=cotangent,
            anchor_hidden=anchor,
            candidate_hidden=candidate,
            qdq_rows=[],
            anchor_context=_context(),
            candidate_context=_context(),
        )
    with pytest.raises(ValueError, match="exceeds"):
        validate_same_context_and_projection(
            cotangent=cotangent,
            anchor_hidden=anchor,
            candidate_hidden=candidate,
            qdq_rows=[_qdq_row(QDQ_DISPLACEMENT_RATIO + 0.01)],
            anchor_context=_context(),
            candidate_context=_context(),
        )


def test_context_guard_rejects_same_shape_swapped_fold_hash() -> None:
    cotangent = torch.ones(1, 2, 3)
    anchor = torch.zeros(1, 2, 3)
    candidate = torch.ones(1, 2, 3)
    anchor_context = {
        "fold": 0,
        "block": 8,
        "task_input_sha256": "fold0",
        "anchor_boundary_input_sha256": "boundary0",
        "anchor_output_sha256": "hidden0",
        "cotangent_sha256": "grad0",
    }
    swapped_candidate_context = {
        "fold": 1,
        "block": 8,
        "task_input_sha256": "fold1",
        "anchor_boundary_input_sha256": "boundary1",
        "anchor_output_sha256": "hidden0",
        "cotangent_sha256": "grad0",
    }
    with pytest.raises(ValueError, match="fold"):
        validate_same_context_and_projection(
            cotangent=cotangent,
            anchor_hidden=anchor,
            candidate_hidden=candidate,
            qdq_rows=[_qdq_row()],
            anchor_context=anchor_context,
            candidate_context=swapped_candidate_context,
        )


def test_cpu_preflight_rejects_non_protocol_or_validation_splits() -> None:
    args = SimpleNamespace(
        selected_count=8,
        source_segments=4,
        task_segments=4,
        seqlen=2048,
        bits=3,
        group_size=128,
        source_dataset="NeelNanda/pile-10k",
        anchor_dataset="wikitext",
        anchor_config="wikitext-2-raw-v1",
        source_split="train",
        anchor_split="train",
    )
    result = cpu_preflight(args)
    assert result["passed"] is True
    assert result["validation_or_test_reads"] == 0

    bad = SimpleNamespace(**vars(args))
    bad.selected_count = 12
    with pytest.raises(ValueError, match="K must be frozen"):
        cpu_preflight(bad)

    bad = SimpleNamespace(**vars(args))
    bad.anchor_split = "validation"
    with pytest.raises(ValueError, match="splits must both be train"):
        cpu_preflight(bad)

    bad = SimpleNamespace(**vars(args))
    bad.source_dataset = "wikitext"
    with pytest.raises(ValueError, match="NeelNanda/pile-10k"):
        cpu_preflight(bad)

    bad = SimpleNamespace(**vars(args))
    bad.anchor_config = "wikitext-103-raw-v1"
    with pytest.raises(ValueError, match="wikitext-2-raw-v1"):
        cpu_preflight(bad)


def test_result_payload_schema_contains_top8_audit_gpu_and_36_layer_scores(tmp_path: Path) -> None:
    rows = []
    for block in range(36):
        rows.append(
            {
                "block": block,
                "linearized_nll_gain": float(100 - block),
                "mean_linearized_nll_gain": float(100 - block),
                "linearized_nll_gain_standard_error": 0.0,
                "fold_count": 4,
                "fold_linearized_nll_gains": [float(100 - block)] * 4,
                "anchor_boundary_input_sha256": [f"i{block}"] * 4,
                "anchor_output_sha256": [f"h{block}"] * 4,
                "cotangent_sha256": [f"g{block}"] * 4,
                "qdq_projection_calls": 7,
                "qdq_projected_calls": 1,
                "qdq_mean_projected_ratio": 0.05,
            }
        )
    result = build_result_payload(
        source=str(tmp_path / "source"),
        anchor=str(tmp_path / "anchor"),
        dataset="pile train + wikitext train",
        configuration={"bits": 3, "group_size": 128},
        anchor_nll=2.0,
        rows=rows,
        selected_count=8,
        topk_values=[8],
        positives=[8, 29, 33, 34],
        physical_gpu="3",
        torch_cuda_device_count=1,
        elapsed_seconds=12.5,
        peak_cuda_allocated_bytes=123,
        peak_cuda_reserved_bytes=456,
        input_hashes={"source_segments_sha256": "a", "task_segments_sha256": "b"},
        frozen_at_unix=1.0,
    )
    assert result["schema_version"] == SCHEMA_VERSION
    assert result["fqss"]["top8_blocks"] == list(range(8))
    assert result["selected_blocks"] == result["fqss"]["top8_blocks"]
    assert result["fqss"]["selected_blocks_equal_top8"] is True
    assert result["fqss"]["top8_recall"] == pytest.approx(0.0)
    assert result["layer_score_count"] == 36
    assert len(result["layer_scores"]) == 36
    assert result["context_qdq_checks"]["observed_36_layer_scores"] is True
    assert result["context_qdq_checks"]["all_layers_have_required_fold_count"] is True
    assert result["gpu"]["exactly_one_visible_gpu"] is True
    assert result["audit"]["checkpoint_writes"] == 0
    assert result["audit"]["validation_or_test_reads"] == 0
    assert result["cost"]["elapsed_probe_seconds"] == pytest.approx(12.5)
