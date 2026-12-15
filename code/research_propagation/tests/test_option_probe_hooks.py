"""Check simultaneous layer response hooks against explicit autograd."""
from types import SimpleNamespace

import pytest
import torch

from research_propagation.option_action_response import continuation_score
from research_propagation.probe_option_action_response import predict_option_responses


def test_frozen_model_hooks_match_all_layer_weight_derivatives():
    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = torch.nn.Embedding(8, 3)
            self.first = torch.nn.Linear(3, 3, bias=False)
            self.second = torch.nn.Linear(3, 8, bias=False)

        def forward(self, input_ids, use_cache=False):
            return SimpleNamespace(logits=self.second(torch.tanh(self.first(self.embedding(input_ids)))))

    model = Toy().double().eval()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(torch.arange(parameter.numel()).reshape(parameter.shape) / (parameter.numel() * 3))
    option = {"input_ids": [1, 2, 3], "context_tokens": 1, "choice_characters": 5}
    documents = [{"id": "toy", "phase": "audit", "encoded_options": [option]}]
    modules = {"model.layers.0.proj": model.first, "model.layers.1.proj": model.second}
    displacements = {name: torch.full_like(module.weight, 0.02).to_sparse() for name, module in modules.items()}
    ids = torch.tensor(option["input_ids"])
    score = continuation_score(model(ids.unsqueeze(0)).logits[0], ids, 1, choice_characters=5)
    gradients = torch.autograd.grad(score, [module.weight for module in modules.values()])
    expected = [(gradient * displacement.to_dense()).sum().item() for gradient, displacement in zip(gradients, displacements.values())]
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    result, forwards, backwards = predict_option_responses(model, modules, displacements, documents, [0, 1], torch.device("cpu"))
    assert forwards == backwards == 1
    assert result[0]["options"][0]["predicted_layer_score_deltas"] == pytest.approx(expected, rel=1e-5, abs=1e-8)
    assert all(not module._forward_hooks for module in modules.values())
    assert all(parameter.grad is None for parameter in model.parameters())
