"""Plot measured PPL versus logical queries, without inventing early CIRS points."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[2]
records=[json.loads(line) for line in (root/'code/research_propagation/results/cost_curve_20260907-183000/measurements.jsonl').read_text().splitlines()]
assert records[-1]['type']=='complete'
fig,ax=plt.subplots(figsize=(6.6,3.6))
for method,label in [('additive','Additive'),('direct','Direct search'),('cirs','CIRS')]:
    rows=[r for r in records if r['type']=='point' and r['method']==method]
    ax.plot([r['action_queries'] for r in rows],[r['test']['perplexity'] for r in rows],marker='o',label=label)
ax.axvline(666,linestyle=':',color='gray',linewidth=1)
ax.text(657,11.94,'CIRS setup: 666 queries',rotation=90,va='center',ha='right',fontsize=8)
ax.set_xlabel('Logical action queries (parent generation excluded)')
ax.set_ylabel('WikiText-2 test PPL, sequence length 2048')
ax.grid(alpha=.2)
ax.legend(frameon=False)
fig.tight_layout()
for suffix in ('pdf','svg'):
    fig.savefig(root/f'img/cost_curve_v26.{suffix}',bbox_inches='tight')
plt.close(fig)
