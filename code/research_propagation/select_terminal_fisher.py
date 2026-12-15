"""Freeze exact six-layer GGN and diagonal-only controls before model audit."""
import argparse
import hashlib
import json
from pathlib import Path
import time
from research_propagation.terminal_fisher_sketch import exact_quadratic_selection


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sketch',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    started=time.perf_counter()
    source=args.sketch/'summary.json'
    s=json.loads(source.read_text())
    result=exact_quadratic_selection(s['task_directional_derivatives'],s['gram'],6)
    result.update({'elapsed_seconds':time.perf_counter()-started,'sketch_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
                   'frozen_at_unix':time.time()})
    (args.output/'selection.json').write_text(json.dumps({'terminal_gram':result['layers'],
        'terminal_diagonal':result['diagonal_only_layers']},indent=2))
    (args.output/'summary.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
