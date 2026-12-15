"""Small CPU integration: real AutoRound visits only selected blocks."""
import torch
from torch.utils.data import DataLoader
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from auto_round import AutoRound
from auto_round.compressors.base import BaseCompressor
from research_propagation.sparse_candidate_config import sparse_configuration


def test_autoround_sparse_scope_preserves_unselected_float_source(monkeypatch):
    # Synthetic weights and tokens: correctness test, not quality evidence.
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=32,
        attention_dropout=0.0,
    )).eval()
    preserved = {name: value.detach().clone() for name, value in model.state_dict().items()
                 if name.startswith('model.layers.1.') or name.startswith('lm_head.')}
    calls = []
    original = BaseCompressor._quantize_block

    def wrapped(self, block, *args, **kwargs):
        calls.append(block.tmp_name)
        return original(self, block, *args, **kwargs)

    monkeypatch.setattr(BaseCompressor, '_quantize_block', wrapped)
    dataset = DataLoader([{'input_ids': torch.arange(8), 'attention_mask': torch.ones(8, dtype=torch.long)}
                          for _ in range(2)], batch_size=1)
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel(
        {str(i): i for i in range(32)}, unk_token='0')), unk_token='0', pad_token='0')
    quantizer = AutoRound(model, tokenizer=tokenizer, dataset=dataset, bits=3, group_size=32,
                         sym=True, iters=1, seqlen=8, nsamples=2, batch_size=1,
                         device_map='cpu', amp=False, enable_torch_compile=False, low_cpu_mem_usage=False,
                         **sparse_configuration([0, 2], 3, 'llama'))
    quantizer.quantize()
    assert calls == ['model.layers.0', 'model.layers.2']
    current = quantizer.model.state_dict()
    for name, value in preserved.items():
        torch.testing.assert_close(current[name], value, rtol=0, atol=0)
    for index in (0, 2):
        assert hasattr(quantizer.model.model.layers[index].self_attn.q_proj, 'scale')
