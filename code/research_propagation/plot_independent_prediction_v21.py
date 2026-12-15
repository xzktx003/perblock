"""Plot recorded independent-set prediction error without fitting new rules."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[2]
data = json.loads((root/'code/research_propagation/results/selection_controls_20260907-123500/independent_prediction_audit.json').read_text())
sizes = [3, 4, 6, 8, 12]
fig, ax = plt.subplots(figsize=(6.0, 3.5), layout='constrained')
for method, label in [('additive', 'Additive'), ('quadratic', 'Pairwise expansion')]:
    ax.plot(sizes, [data['summary'][str(s)]['risks']['mean_nll'][method+'_mae'] for s in sizes], marker='o', label=label)
ax.set(xlabel='Number of substituted blocks', ylabel='Mean absolute NLL prediction error', xticks=sizes)
ax.spines[['top', 'right']].set_visible(False)
ax.legend(frameon=False)
for ext in ('pdf', 'svg'):
    fig.savefig(root/f'img/independent_prediction_v21.{ext}')
