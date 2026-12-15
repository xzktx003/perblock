"""Export a frozen accepted code patch while preserving all anchor metadata/tensors."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def export(anchor: Path, patch: Path, selection: Path, output: Path):
    accepted = set(json.loads(selection.read_text())['accepted_blocks'])
    if output.exists():
        raise FileExistsError(output)
    with safe_open(patch, framework='pt', device='cpu') as handle:
        replacements = {}
        for key in handle.keys():
            if not key.startswith('model.layers.') or not key.endswith('.qweight'):
                raise ValueError('patch can contain decoder qweight tensors only')
            if int(key.split('.')[2]) in accepted:
                replacements[key] = handle.get_tensor(key)
    if accepted != {int(k.split('.')[2]) for k in replacements}:
        raise ValueError('accepted block missing from patch')
    output.mkdir(parents=True)
    seen, changes = set(), []
    for path in sorted(anchor.iterdir()):
        if path.is_file() and path.suffix != '.safetensors':
            shutil.copy2(path, output / path.name)
        elif path.is_file():
            with safe_open(path, framework='pt', device='cpu') as handle:
                tensors = {}
                for key in handle.keys():
                    tensor = handle.get_tensor(key)
                    if key in replacements:
                        value = replacements[key]
                        if value.shape != tensor.shape or value.dtype != tensor.dtype:
                            raise ValueError('patch shape/dtype differs from anchor')
                        seen.add(key)
                        changes.append({'tensor': key, 'changed_packed_words': int((value != tensor).sum()),
                                        'before_sha256': hashlib.sha256(tensor.numpy().tobytes()).hexdigest(),
                                        'after_sha256': hashlib.sha256(value.numpy().tobytes()).hexdigest()})
                        tensor = value
                    tensors[key] = tensor
                save_file(tensors, str(output / path.name), metadata=handle.metadata())
    if seen != set(replacements):
        raise ValueError('patch tensor missing from anchor checkpoint')
    audit = {'anchor': str(anchor.resolve()), 'patch': str(patch.resolve()),
             'selection_sha256': hashlib.sha256(selection.read_bytes()).hexdigest(),
             'patch_sha256': hashlib.sha256(patch.read_bytes()).hexdigest(),
             'accepted_blocks': sorted(accepted), 'changes': changes,
             'unmodified_tensors_and_metadata_copied_from_anchor': True}
    return audit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('anchor', 'patch', 'selection', 'output', 'audit'):
        p.add_argument('--' + name, type=Path, required=True)
    args = p.parse_args()
    result = export(args.anchor, args.patch, args.selection, args.output)
    args.audit.write_text(json.dumps(result, indent=2))
    print(json.dumps({'accepted_blocks': result['accepted_blocks'], 'changed_tensors': len(result['changes'])}))


if __name__ == '__main__':
    main()
