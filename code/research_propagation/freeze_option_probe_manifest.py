"""Freeze a tiny ARC train-only diagnostic before any model response is read."""
import argparse
import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace


def encode_option(tokenizer, context, choice):
    from lm_eval.api.model import TemplateLM
    # Invoke the installed harness implementation, not a second boundary rule.
    adapter = SimpleNamespace(tok_encode=lambda text: tokenizer.encode(text, add_special_tokens=False))
    prefix, suffix = TemplateLM._encode_pair(adapter, context, ' ' + choice)
    if not prefix or not suffix or not choice:
        raise ValueError('nonempty context, continuation and choice required')
    return {'input_ids':prefix+suffix, 'context_tokens':len(prefix),
            'choice_characters':len(choice)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--probe',type=Path,required=True)
    p.add_argument('--train-arrow',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--start-row',type=int,default=0)
    p.add_argument('--construction-count',type=int,default=8)
    p.add_argument('--audit-count',type=int,default=8)
    p.add_argument('--allow-construction-labels',action='store_true')
    p.add_argument('--confirmation-only',action='store_true')
    args = p.parse_args()
    if args.confirmation_only and args.allow_construction_labels:
        raise ValueError('confirmation labels cannot be used for construction')
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.train_arrow.name != 'ai2_arc-train.arrow' or 'ARC-Challenge' not in str(args.train_arrow):
        raise ValueError('explicit ARC-Challenge training Arrow required')
    from datasets import Dataset
    from transformers import AutoTokenizer
    anchor = json.loads((args.probe/'summary.json').read_text())['protocol']['anchor']
    tokenizer = AutoTokenizer.from_pretrained(anchor)
    data = Dataset.from_file(str(args.train_arrow))
    start, construction, audit = args.start_row, args.construction_count, args.audit_count
    if start < 0 or construction <= 0 or audit <= 0 or start + construction + audit > len(data):
        raise ValueError('valid disjoint construction/audit training row ranges required')
    docs = []
    for index in range(start, start + construction + audit):
        row = data[index]
        context = f"Question: {row['question']}\nAnswer:"
        choices = row['choices']['text']
        encoded = [encode_option(tokenizer,context,c) for c in choices]
        if max(len(x['input_ids']) for x in encoded) > 2048:
            raise ValueError('diagnostic does not silently truncate examples')
        docs.append({'id':row['id'],'train_row':index,
            'phase':'confirmation' if args.confirmation_only else ('construction' if index<start + construction else 'audit'),
            'context':context,'choices':choices,
            'gold_index':row['choices']['label'].index(row['answerKey']),
            'encoded_options':encoded,
            'input_sha256':hashlib.sha256(json.dumps(encoded,sort_keys=True).encode()).hexdigest()})
    if len({d['id'] for d in docs}) != len(docs):
        raise ValueError('duplicate training IDs')
    payload = {'protocol':{'anchor':anchor,'task':'arc_challenge','split':'train',
        'train_arrow':str(args.train_arrow.resolve()),'train_arrow_sha256':hashlib.sha256(args.train_arrow.read_bytes()).hexdigest(),
        'selection':f'train rows [{start}, {start + construction + audit}), no score-dependent selection',
        'scoring':'zero-shot harness context, space delimiter, sum loglikelihood / original choice characters',
        'frozen_at_unix':time.time(),'max_context':2048,
        'scope':('frozen-patch confirmation only; all gold labels forbidden for selection' if args.confirmation_only else
                'code-atom mechanism diagnostic; construction gold allowed for fitting, audit gold forbidden for selection'
                 if args.allow_construction_labels else 'mechanism diagnostic only; gold labels for audit, never action selection'),
        'construction_labels_allowed':args.allow_construction_labels},
        'diagnostic_layers':[0,7,14,21,28,35],'documents':docs}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as f:
        json.dump(payload,f,indent=2)
        f.write('\n')
    print(json.dumps({'output':str(args.output),'ids':[d['id'] for d in docs],
                     'sha256':hashlib.sha256(args.output.read_bytes()).hexdigest()}))


if __name__=='__main__':
    main()
