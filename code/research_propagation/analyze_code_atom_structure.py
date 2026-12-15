"""Describe frozen edit concentration without running or changing a model."""
import argparse
from collections import Counter
import json
from pathlib import Path


def input_width(name, config):
    if name.endswith('down_proj'):
        return config['intermediate_size']
    if name.endswith('o_proj'):
        return config['num_attention_heads'] * config['head_dim']
    return config['hidden_size']


def describe(layout, ids, config):
    counts = {name: Counter() for name in ('module', 'head', 'input_column', 'output_row', 'quant_group', 'direction')}
    for atom in ids:
        matches = [row for row in layout if row['start'] <= atom < row['stop']]
        if len(matches) != 1:
            raise ValueError('atom layout mismatch')
        entry = matches[0]
        name = entry['module']
        offset = atom - entry['start']
        width = input_width(name, config)
        row, col = divmod(entry['indices'][offset], width)
        counts['module'][name] += 1
        counts['input_column'][f'{name}:{col}'] += 1
        counts['output_row'][f'{name}:{row}'] += 1
        counts['quant_group'][f'{name}:out{row}:group{col//128}'] += 1
        counts['direction'][str(entry['directions'][offset])] += 1
        if any(name.endswith(suffix) for suffix in ('q_proj', 'k_proj', 'v_proj')):
            counts['head'][f'{name}:head{row//config["head_dim"]}'] += 1
    return {name: {'unique': len(c), 'top10': c.most_common(10)} for name, c in counts.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--layout', type=Path, required=True)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--selection', type=Path, action='append', required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    metadata = json.loads(args.layout.read_text())
    config = json.loads(args.config.read_text())
    result = {'scope': 'post-selection descriptive structure, not a causal mechanism or a new selector',
              'bank': describe(metadata['layout'], [i for row in metadata['layout'] for i in range(row['start'], row['stop'])], config),
              'bank_column_396_by_module': {
                  row['module']: {'total': row['stop'] - row['start'],
                                  'column_396': sum(i % input_width(row['module'], config) == 396 for i in row['indices'])}
                  for row in metadata['layout']}, 'selections': {}}
    for path in args.selection:
        frozen = json.loads(path.read_text())
        for rule, selection in frozen['selections'].items():
            result['selections'][f'{path.parent.name}:{rule}'] = describe(metadata['layout'], selection['global_ids'], config)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
