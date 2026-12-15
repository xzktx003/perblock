import json
import torch
from safetensors.torch import save_file, load_file
from research_propagation.export_anchor_code_patch import export


def test_export_changes_only_selected_qweight(tmp_path):
    anchor = tmp_path / 'anchor'
    anchor.mkdir()
    tensors = {'model.layers.0.a.qweight': torch.tensor([[1]], dtype=torch.int32),
               'model.layers.1.a.qweight': torch.tensor([[2]], dtype=torch.int32),
               'model.layers.0.a.scales': torch.tensor([[0.1]], dtype=torch.float16)}
    save_file(tensors, str(anchor / 'model.safetensors'))
    (anchor / 'config.json').write_text('{"bits":3}')
    patch = tmp_path / 'patch.safetensors'
    save_file({'model.layers.0.a.qweight': torch.tensor([[3]], dtype=torch.int32),
               'model.layers.1.a.qweight': torch.tensor([[4]], dtype=torch.int32)}, str(patch))
    selection = tmp_path / 'selection.json'
    selection.write_text(json.dumps({'accepted_blocks': [0]}))
    out = tmp_path / 'out'
    audit = export(anchor, patch, selection, out)
    saved = load_file(str(out / 'model.safetensors'))
    assert saved['model.layers.0.a.qweight'].item() == 3
    assert torch.equal(saved['model.layers.1.a.qweight'], tensors['model.layers.1.a.qweight'])
    assert torch.equal(saved['model.layers.0.a.scales'], tensors['model.layers.0.a.scales'])
    assert (out / 'config.json').read_bytes() == (anchor / 'config.json').read_bytes()
    assert audit['accepted_blocks'] == [0]
