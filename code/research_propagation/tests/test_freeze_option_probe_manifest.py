import pytest
from research_propagation.freeze_option_probe_manifest import encode_option


class CharacterTokenizer:
    def encode(self, text, add_special_tokens=False):
        assert not add_special_tokens
        return [ord(c) for c in text]


def test_harness_moves_trailing_context_space_to_continuation():
    result = encode_option(CharacterTokenizer(), 'Question: x\nAnswer: ', 'two words')
    assert result['context_tokens'] == len('Question: x\nAnswer:')
    assert result['input_ids'] == list(map(ord, 'Question: x\nAnswer:  two words'))
    assert result['choice_characters'] == 9


def test_empty_choice_is_rejected():
    with pytest.raises(ValueError):
        encode_option(CharacterTokenizer(), 'Answer:', '')
