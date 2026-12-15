"""Apply the shared certification gate to one frozen control proposal."""
import argparse
import hashlib
import json
from pathlib import Path
from research_propagation.certify_finite_resolution_risk import resolution_gate


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--proposal',type=Path,required=True)
    p.add_argument('--measurements',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    raw=args.manifest.read_bytes(); m=json.loads(raw)
    proposal=json.loads(args.proposal.read_text())
    records=[json.loads(x) for x in args.measurements.read_text().splitlines()]
    digest=hashlib.sha256(raw).hexdigest()
    if proposal['manifest_sha256']!=digest or records[0]['manifest_sha256']!=digest:
        raise ValueError('frozen manifest mismatch')
    measurements=[x for x in records if x['type']=='measurement']
    if records[-1]['type']!='complete' or len(measurements)!=1 or measurements[0]['blocks']!=proposal['proposed_blocks']:
        raise ValueError('incomplete or different proposal')
    source=json.loads(Path(m['source']).read_text())
    gate=resolution_gate(records[0]['anchor_risk'],measurements[0]['risk'],confidence_delta=.05,margin_cap=4.,min_nll_improvement=1e-5)
    result={'method':'direct_exact_search_equal_queries','anchor':source['anchor'],'candidate':source['candidate'],
            'proposed_blocks':proposal['proposed_blocks'],'accepted_blocks':proposal['proposed_blocks'] if gate['accepted'] else [],
            'gate':gate,'test_metrics_used':False,'manifest_sha256':digest}
    with args.output.open('x') as f:
        json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
