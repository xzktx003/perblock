"""Explicit sparse training scope for Qwen3/Llama candidate generation.

The intermediate export is NOT a deployable W3 model: nonselected layers remain
floating point and must never be evaluated as a final method. Compose selected
packed blocks into the existing W3 anchor to obtain the deployment artifact.
"""

PROJECTIONS = ('self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj',
               'self_attn.o_proj', 'mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj')


def sparse_configuration(indices, depth, model_type, bits=3):
    if model_type not in ('qwen3', 'llama'):
        raise ValueError('sparse scope currently supports qwen3 and llama only')
    if not indices or any(type(i) is not int for i in indices):
        raise ValueError('nonempty integer block indices required; empty means reuse anchor without training')
    if len(set(indices)) != len(indices) or min(indices) < 0 or max(indices) >= depth:
        raise ValueError('duplicate or out-of-range block index')
    selected = sorted(indices)
    # Each gap starts a separate cached-input group. Putting nonadjacent blocks
    # into one group would incorrectly feed one block directly into the next.
    groups = []
    for index in selected:
        if not groups or index != groups[-1][-1] + 1:
            groups.append([])
        groups[-1].append(index)
    layers = {f'model.layers.{i}.{suffix}': {'bits': bits if i in selected else 16}
              for i in range(depth) for suffix in PROJECTIONS}
    layers['lm_head'] = {'bits': 16}
    return dict(layer_config=layers,
                to_quant_block_names=[[f'model.layers.{i}' for i in group] for group in groups])
