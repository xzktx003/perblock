import pytest
import torch

from research_propagation.collect_attention_prefix_moments import attention_rows, fixed_query_indices, prefix_moments_for_layer


def test_fixed_query_indices_are_unique_endpoints():
    q = fixed_query_indices(2048, 64)
    assert q[0].item() == 0
    assert q[-1].item() == 2047
    assert q.unique().numel() == 64


def test_attention_rows_apply_causal_softmax_and_head_grouping():
    query = torch.ones(1, 4, 4, 1)
    key = torch.ones(1, 2, 4, 1)
    rows = attention_rows(query, key, torch.tensor([0, 2]), scaling=1.0)
    assert rows.shape == (1, 4, 2, 4)
    torch.testing.assert_close(rows[0, 0, 0], torch.tensor([1.0, 0.0, 0.0, 0.0]))
    torch.testing.assert_close(rows[0, 3, 1], torch.tensor([1 / 3, 1 / 3, 1 / 3, 0.0], dtype=torch.float32), atol=2e-3, rtol=0)


def test_prefix_moments_recover_first_token_column_scalar():
    hidden = torch.zeros(1, 4, 3)
    hidden[0, 0, 2] = 5.0
    query = torch.ones(1, 2, 4, 1)
    key = torch.ones(1, 1, 4, 1)
    value = torch.arange(4, dtype=torch.float32).reshape(1, 1, 4, 1)
    # actual attention output is set to reconstructed eager output for zero audit error.
    alpha = attention_rows(query, key, torch.tensor([0, 1]), scaling=1.0)
    actual = torch.zeros(1, 4, 2)
    actual[:, :2] = torch.matmul(alpha, value.expand(-1, 2, -1, -1)).transpose(1, 2).reshape(1, 2, 2)
    mm, md, dd, audits = prefix_moments_for_layer(hidden, query, key, value, actual, torch.tensor([0, 1]), scaling=1.0)
    # q0: d=1,m=5 ; q1 per head d=.5,m=2.5. Two query heads.
    assert dd[0].item() == pytest.approx(2 * (1.0**2 + 0.5**2), abs=1e-3)
    assert md[0, 2].item() == pytest.approx(2 * (5.0 * 1.0 + 2.5 * 0.5), abs=1e-2)
    assert mm[0, 2].item() == pytest.approx(2 * (5.0**2 + 2.5**2), abs=1e-1)
    assert max(row["rmse"] for row in audits) < 1e-6


def test_boolean_and_additive_masks_agree():
    query = torch.ones(1, 2, 4, 1)
    key = torch.ones(1, 1, 4, 1)
    mask = torch.tensor([[[[True, False, True, True]]]])
    bias = torch.where(mask, 0., -torch.inf)
    boolean = attention_rows(query, key, torch.tensor([0, 2]), scaling=1., attention_mask=mask)
    additive = attention_rows(query, key, torch.tensor([0, 2]), scaling=1., attention_mask=bias)
    torch.testing.assert_close(boolean, additive)
    assert boolean[0,0,1,1] == 0
    assert boolean[0,0,1,0] == .5
