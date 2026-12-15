"""Render the complete frozen certification audit, including failures."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parents[2]
data = json.loads((root / 'code/research_propagation/results/certification_distribution_20260907-181000/run/summary.json').read_text())['results']
models = ['cirs', 'additive', 'direct', 'tessera_anchor', 'autoround_anchor']
windows = ['wiki_original', 'wiki_shift_0', 'wiki_shift_1', 'wiki_shift_2', 'c4_0', 'c4_1', 'c4_2']
sizes = [4, 8, 16, 24]
matrix = np.zeros((5, 28))
for i, model in enumerate(models):
    for j, window in enumerate(windows):
        for k, size in enumerate(sizes):
            row = next(r for r in data if r['model'] == model and r['window'] == window and r['segments'] == size)
            matrix[i, j*4+k] = 2 if row['strict_accepted'] else int(row['finite_resolution_gate']['accepted'])
fig, ax = plt.subplots(figsize=(12, 3.3))
from matplotlib.colors import ListedColormap, BoundaryNorm
ax.imshow(matrix, cmap=ListedColormap(['#d9d9d9', '#80b1d3', '#238b45']), norm=BoundaryNorm([-.5,.5,1.5,2.5], 3), aspect='auto')
ax.set_yticks(range(5), ['CIRS', 'Additive', 'Direct', 'Tessera anchor', 'AutoRound + Tessera'])
ax.set_xticks(range(28), sizes*7, fontsize=8)
ax.set_xlabel('Segments per window (nested prefixes, not independent repetitions)')
for j, label in enumerate(['Wiki original','Wiki shift 1','Wiki shift 2','Wiki shift 3','C4 window 1','C4 window 2','C4 window 3']):
    ax.text(j*4+1.5, -.75, label, ha='center', fontsize=8)
    if j:
        ax.axvline(j*4-.5, color='white', linewidth=2)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=c, label=l) for c,l in [('#d9d9d9','Reject'),('#80b1d3','Resolution only'),('#238b45','Strict also passes')]], loc='upper center', bbox_to_anchor=(.5,-.28), ncol=3, frameon=False)
fig.tight_layout()
for suffix in ('pdf','svg'):
    fig.savefig(root / f'img/certification_distribution_v25.{suffix}', bbox_inches='tight')
plt.close(fig)
