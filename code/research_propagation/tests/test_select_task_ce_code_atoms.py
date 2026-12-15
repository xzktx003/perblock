import pytest
import torch
import torch.nn.functional as F

from research_propagation.select_nll_code_atoms import rank_lowest_mean_scores
from research_propagation.select_task_ce_code_atoms import accumulate_streamed_chain_rule, construction_documents, task_ce_coefficients


def _doc(doc_id, phase, gold=0):
    return {
        "id": doc_id,
        "phase": phase,
        "choices": ["A", "B", "C", "D"],
        "gold_index": gold,
        "encoded_options": [
            {"input_ids": [1, 2, 3], "context_tokens": 2, "choice_characters": 1},
            {"input_ids": [1, 2, 4], "context_tokens": 2, "choice_characters": 1},
            {"input_ids": [1, 2, 5], "context_tokens": 2, "choice_characters": 1},
            {"input_ids": [1, 2, 6], "context_tokens": 2, "choice_characters": 1},
        ],
    }


def _manifest(construction=16, audit=16):
    docs = [_doc(f"c{i}", "construction", i % 4) for i in range(construction)]
    docs += [_doc(f"a{i}", "audit", i % 4) for i in range(audit)]
    return {"protocol": {"anchor": "anchor", "task": "arc_challenge", "max_context": 16},
            "diagnostic_layers": [0], "documents": docs}


def test_task_ce_coefficients_match_autograd_gradient():
    scores = torch.tensor([[1.0, 0.0, -1.0, 2.0], [0.5, -0.5, 1.0, 0.0]], dtype=torch.float64, requires_grad=True)
    gold = torch.tensor([3, 0])
    loss = F.cross_entropy(scores, gold, reduction="mean")
    expected = torch.autograd.grad(loss, scores)[0]
    torch.testing.assert_close(task_ce_coefficients(scores.detach(), gold), expected)
    assert task_ce_coefficients(scores.detach(), gold).sum(1).abs().max() < 1e-12


def test_task_ce_coefficients_reject_bad_shapes_and_nonfinite():
    with pytest.raises(ValueError, match=r"\[documents, 4\]"):
        task_ce_coefficients(torch.zeros(2, 3), torch.zeros(2, dtype=torch.long))
    with pytest.raises(ValueError, match="finite"):
        task_ce_coefficients(torch.tensor([[float("nan"), 0, 0, 0.0]]), torch.tensor([0]))
    with pytest.raises(ValueError, match=r"\[0, 3\]"):
        task_ce_coefficients(torch.zeros(1, 4), torch.tensor([4]))


def test_construction_documents_use_only_construction_phase_and_reject_audit_leakage():
    docs = construction_documents(_manifest())
    assert len(docs) == 16
    assert {doc["phase"] for doc in docs} == {"construction"}
    assert [doc["id"] for doc in docs] == [f"c{i}" for i in range(16)]
    with pytest.raises(ValueError, match="exactly 16"):
        construction_documents(_manifest(construction=15, audit=17))
    bad = _manifest()
    bad["documents"][0]["encoded_options"] = bad["documents"][0]["encoded_options"][:3]
    bad["documents"][0]["choices"] = bad["documents"][0]["choices"][:3]
    with pytest.raises(ValueError, match="four options"):
        construction_documents(bad)


def test_ranking_for_task_ce_scores_is_lowest_and_stable():
    atom_scores = torch.tensor([[0.0, -2.0, -2.0, 1.0, -3.0]])
    assert rank_lowest_mean_scores(atom_scores, 4) == [4, 1, 2, 0]


def test_streamed_chain_rule_matches_static_float32_response_arithmetic():
    responses = torch.tensor([[0.1, -0.2, 0.3], [1.25, -2.5, 3.5]], dtype=torch.float64)
    coeff = torch.tensor([0.125, -0.75], dtype=torch.float64)
    streamed = torch.zeros(5, dtype=torch.float64)
    accumulate_streamed_chain_rule(streamed, 1, 4, responses[0], float(coeff[0]))
    accumulate_streamed_chain_rule(streamed, 1, 4, responses[1], float(coeff[1]))
    expected = torch.zeros(5, dtype=torch.float64)
    expected[1:4] = (responses.float().double() * coeff[:, None]).sum(0)
    torch.testing.assert_close(streamed, expected)
