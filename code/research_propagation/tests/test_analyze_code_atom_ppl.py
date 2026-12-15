import pytest
from research_propagation.analyze_code_atom_ppl import compare_ppl


def test_paired_ppl_rejects_mismatched_input_and_computes_log_ratio():
    def result(nll):
        return {"segment_results": [{"segment": i, "tokens": 2, "input_sha256": str(i), "nll_sum": nll} for i in range(2)]}
    left, right = result(2), result(4)
    assert compare_ppl(left, right)["mean"] == -1
    right["segment_results"][0]["input_sha256"] = "changed"
    with pytest.raises(ValueError, match="inputs"):
        compare_ppl(left, right)
