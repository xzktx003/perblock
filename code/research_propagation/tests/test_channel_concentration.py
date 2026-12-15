import torch
import pytest
from research_propagation.probe_channel_concentration import channel_moments


def test_constant_spike_and_zero_are_distinguished():
    result = channel_moments(torch.tensor([[2., 4., 0.], [2., 0., 0.],
                                           [2., 0., 0.], [2., 0., 0.]]))
    assert result['mean_fraction'] == pytest.approx([1., .25, 0.])
    assert result['peak_token_energy_fraction'] == pytest.approx([.25, 1., 0.])
    assert result['second_moment'] == pytest.approx([4., 4., 0.])
    assert result['first_token'] == [2., 4., 0.]
    assert result['token_count'] == 4
