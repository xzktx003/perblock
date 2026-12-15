"""Validate completed replication lanes and freeze direct-search proposal."""
import argparse
import hashlib
import json
from pathlib import Path
from research_propagation.audit_set_predictions import audit


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--result',type=Path,required=True)
    args=parser.parse_args()
    raw=(args.result/'manifest.json').read_bytes()
    manifest=json.loads(raw)
    digest=hashlib.sha256(raw).hexdigest()
    source_raw=Path(manifest['source']).read_bytes()
    if hashlib.sha256(source_raw).hexdigest()!=manifest['source_sha256']:
        raise ValueError('source changed')
    source=json.loads(source_raw)
    independent=[json.loads(l) for l in (args.result/'independent_measurements.jsonl').read_text().splitlines()]
    direct=[json.loads(l) for l in (args.result/'direct_measurements.jsonl').read_text().splitlines()]
    for records in (independent,direct):
        if records[0]['manifest_sha256']!=digest or records[-1]['type']!='complete':
            raise ValueError('incomplete or mismatched lane')
    measured=[r for r in independent if r['type']=='measurement']
    if [r['blocks'] for r in measured]!=manifest['independent_mechanism_sets']:
        raise ValueError('independent sets incomplete or reordered')
    source['exact_screen_results']=[dict(blocks=r['blocks'],exact_screen_risk=r['risk']) for r in measured]
    result=audit(source)
    result['interpretation']='Frozen score-independent subsets on the original screening text, not independently sampled text.'
    result['manifest_sha256']=digest
    last=direct[-1]
    queries=[r for r in direct if r['type']=='measurement']
    if len(queries)!=manifest['direct_search']['budget'] or last['queries']!=len(queries):
        raise ValueError('direct query budget mismatch')
    if len({tuple(r['blocks']) for r in queries})!=len(queries):
        raise ValueError('duplicate direct query')
    proposal={k:v for k,v in last.items() if k!='trace'}
    proposal['measurements_sha256']=hashlib.sha256((args.result/'direct_measurements.jsonl').read_bytes()).hexdigest()
    for name,value in [('independent_prediction_audit.json',result),('frozen_direct_proposal.json',proposal)]:
        with (args.result/name).open('x') as f:
            json.dump(value,f,indent=2)
            f.write('\n')
    print(json.dumps(result['summary'],indent=2))
    print(json.dumps(proposal,indent=2))


if __name__=='__main__':
    main()
