from pathlib import Path

import pytest

from research_propagation.evaluate_identical_sparse_pair import inference_checkpoint_hashes


def checkpoint(root, payload=b'x'):
    root.mkdir()
    for name in ('config.json','generation_config.json','quantization_config.json',
                 'tokenizer.json','tokenizer_config.json','chat_template.jinja',
                 'model.safetensors.index.json','model-00001-of-00001.safetensors'):
        (root/name).write_bytes(payload+name.encode())


def test_inference_checkpoint_hashes_match_equal_files(tmp_path):
    checkpoint(tmp_path/'a')
    checkpoint(tmp_path/'b')
    assert inference_checkpoint_hashes(tmp_path/'a') == inference_checkpoint_hashes(tmp_path/'b')


def test_inference_checkpoint_hashes_rejects_missing_shards(tmp_path):
    root = tmp_path/'bad'
    checkpoint(root)
    (root/'model-00001-of-00001.safetensors').unlink()
    with pytest.raises(FileNotFoundError):
        inference_checkpoint_hashes(root)
