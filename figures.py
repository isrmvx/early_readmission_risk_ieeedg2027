"""The two figures of the paper. Run after evaluate.py and baselines.py:  python figures.py  ->  figures/Fig1, Fig2 (.png, .pdf)"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
INK, MUTED = '#191919', '#666666'
plt.rcParams.update({'font.size': 8, 'font.family': 'DejaVu Sans', 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42,
                     'text.color': INK, 'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK, 'axes.edgecolor': MUTED, 'axes.linewidth': .6})
R = Path('results'); F = Path('figures'); F.mkdir(exist_ok=True)
# fixed model -> colour and marker mapping in every figure (colour-blind-checked blue / orange / aqua)
STYLE = {'LR': ('#257de0', 'o'), 'RF': ('#f47230', 's'), 'XGB': ('#00b894', '^')}
CAPS = [1, 5, 10, 20, 30]
def save(fig, name):
    for ext in ('png', 'pdf'): fig.savefig(F / f'{name}.{ext}', dpi=450, bbox_inches='tight', pad_inches=.03)
    plt.close(fig)

# Fig. 1  recall change B -> D with paired patient-bootstrap intervals
ci = pd.read_csv(R / 'paired_bootstrap.csv').query('base=="B" and extended=="D"')
fig, ax = plt.subplots(figsize=(3.24, 2.2), layout='constrained')
ax.axhline(0, color=MUTED, lw=.8)
for i, (m, (c, mk)) in enumerate(STYLE.items()):
    t = ci[ci.model == m]
    ax.errorbar(np.arange(5) + (i - 1) * .2, 100 * t.delta_recall, yerr=100 * np.array([t.delta_recall - t.lower, t.upper - t.delta_recall]), fmt=mk, color=c, label=m, capsize=2, ms=4.5, lw=1.1)
ax.set(xticks=range(5), xticklabels=CAPS, ylim=(-2.6, 2.8), xlabel='Share of discharges selected (%)', ylabel='Recall change (pp)')
ax.legend(ncol=3, frameon=False, loc='upper center', handletextpad=.1, columnspacing=.8); ax.grid(axis='y', alpha=.18, lw=.5)
save(fig, 'Fig1')

# Fig. 2  slots replaced: added fields versus the same fields shuffled (two schemes, mean of 10 shuffles), one panel per model
ch = pd.read_csv(R / 'changes.csv').query('split=="test" and base=="B" and extended=="D"')
pl = pd.read_csv(R / 'baseline_placebo.csv').groupby(['scheme', 'model', 'capacity']).replaced_pct.mean()
LINES = [('added fields', '-', 1.5, True), ('shuffled within strata', (0, (4, 2)), 1.2, False), ('shuffled', (0, (1, 1.6)), 1.2, False)]
fig, axes = plt.subplots(1, 3, figsize=(3.24, 2.05), sharey=True, layout='constrained')
for ax, (m, (c, mk)) in zip(axes, STYLE.items()):
    t = ch[ch.model == m]
    series = [list(100 * (1 - t.overlap)), [pl['conditional', m, q] for q in CAPS], [pl['shuffled', m, q] for q in CAPS]]
    for (label, ls, lw, filled), v in zip(LINES, series):
        ax.plot(CAPS, v, color=c, marker=mk, ms=3.6, lw=lw, ls=ls, markerfacecolor=c if filled else 'white')
    ax.set_title(m, fontsize=8, pad=3); ax.set(xticks=[1, 10, 20, 30], ylim=(0, 31)); ax.grid(axis='y', alpha=.18, lw=.5); ax.tick_params(labelsize=7)
axes[0].set_ylabel('Slots replaced (%)'); fig.supxlabel('Share of discharges selected (%)', fontsize=8)
fig.legend(handles=[Line2D([], [], color=MUTED, lw=lw, ls=ls, label=label) for label, ls, lw, _ in LINES], frameon=False, loc='outside upper center', ncol=3, fontsize=7, handlelength=2.1, columnspacing=1.0)
save(fig, 'Fig2')
