"""Check a rebuild. Run from this directory after reproduce.py (reproduce.py runs it as its last step).

1. Every table in results/ is compared with its reference copy in expected/ (absolute tolerance 1e-8).
2. Every cell of Tables II-V of the paper (expected/manuscript_tables.json) is recomputed from results/
   and compared with the printed value.
Exit code 0 and the word PASS mean that both checks succeeded.
"""
import json, sys
import numpy as np, pandas as pd
from pathlib import Path
R, E = Path('results'), Path('expected'); bad = []; M = ['LR', 'RF', 'XGB']

# ---- 1. results against the reference copies
for f in sorted(E.glob('*.csv')):
    try: pd.testing.assert_frame_equal(pd.read_csv(R / f.name), pd.read_csv(f), check_exact=False, atol=1e-8, rtol=0)
    except (AssertionError, FileNotFoundError) as e: bad.append(f'{f.name}: {str(e).strip().splitlines()[0]}')
def same(a, b, path):
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys(): bad.append(f'{path}: keys differ'); return
        for k in a: same(a[k], b[k], f'{path}/{k}')
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b): bad.append(f'{path}: length differs'); return
        for i, (x, y) in enumerate(zip(a, b)): same(x, y, f'{path}/{i}')
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        if abs(a - b) > 1e-6: bad.append(f'{path}: {a} != {b}')
    elif a != b: bad.append(f'{path}: {a!r} != {b!r}')
for f in sorted(E.glob('*.json')):
    if f.name == 'manuscript_tables.json': continue
    try: same(json.loads((R / f.name).read_text(encoding='utf8')), json.loads(f.read_text(encoding='utf8')), f.name)
    except FileNotFoundError: bad.append(f'{f.name}: missing in results/')
n_files = len(list(E.glob('*.csv'))) + len(list(E.glob('*.json'))) - 1

# ---- 2. tables of the paper
T = json.loads((E / 'manuscript_tables.json').read_text(encoding='utf8')); cells = 0
minus = lambda s: s.replace('-', '−')
f1 = lambda x: f'{x:.1f}'
d2 = lambda x: '0.00' if round(x, 2) == 0 else minus(f'{x:+.2f}')
def check(table, label, got, want):
    global cells
    cells += len(want)
    if list(got) != list(want): bad.append(f'Table {table}, {label}: computed {list(got)} but the paper prints {list(want)}')
met = pd.read_csv(R / 'metrics.csv').query('split=="test"').set_index(['model', 'set'])
cap = pd.read_csv(R / 'capacity.csv').query('split=="test" and capacity==10').set_index(['model', 'features'])
for model, s, *want in T['II'][1:]:
    h, v = met.loc[(model, s)], cap.loc[(model, s)]
    check('II', f'{model} {s}', [f'{h.auc:.4f}'[1:], f'{h.ap:.4f}'[1:], f'{h.brier:.5f}'[1:], str(int(v.events)), f'{v.recall:.2%}'], want)
ch = pd.read_csv(R / 'changes.csv').query('split=="test" and base=="B" and extended=="D" and capacity==10').set_index('model')
ci = pd.read_csv(R / 'paired_bootstrap.csv').query('base=="B" and extended=="D" and capacity==10').set_index('model')
for model, *want in T['III'][1:]:
    c, b = ch.loc[model], ci.loc[model]
    check('III', model, [str(int(c.replacements)), str(int(c.gained_events)), str(int(c.displaced_events)), minus(f'{int(c.net_events):+d}'),
                         minus(f'{100 * b.delta_recall:+.2f} [{100 * b.lower:.2f}, {100 * b.upper:.2f}]')], want)
real = {m: 100 * (1 - ch.loc[m, 'overlap']) for m in M}
pl = pd.read_csv(R / 'baseline_placebo.csv').query('capacity==10').groupby(['scheme', 'model']).replaced_pct.mean()
seed = pd.read_csv(R / 'baseline_seed.csv').query('capacity==10 and kind=="B to B, different seed"').replaced_pct.mean()
rs = pd.read_csv(R / 'baseline_resample.csv').query('capacity==10 and kind=="B to B, different resample"').groupby('model').replaced_pct.mean()
sp = pd.read_csv(R / 'splits.csv'); sp['ex_c'] = sp.replaced_pct - sp.conditional_replaced_pct
msd = lambda col: [f'{sp[sp.model == m][col].mean():.1f} ({sp[sp.model == m][col].std(ddof=1):.1f})' for m in M]
want_rows = [r for r in T['IV'][1:] if any(r[1:])]
got_rows = [[f1(real[m]) for m in M], [f1(pl['shuffled', m]) for m in M], [f1(pl['conditional', m]) for m in M],
            [f1(real[m] - pl['conditional', m]) for m in M], ['—', f1(seed), '—'], [f1(rs[m]) for m in M],
            msd('replaced_pct'), msd('placebo_replaced_pct'), msd('conditional_replaced_pct'), msd('ex_c')]
assert len(want_rows) == len(got_rows)
for w, g_ in zip(want_rows, got_rows): check('IV', w[0], g_, w[1:])
o = pd.read_csv(R / 'one_per_patient.csv'); rows = [r for r in T['V'][1:] if any(r[1:])]; assert len(rows) == 6
for k, analysis in enumerate(['first encounter, models as fitted', 'first encounter, models refitted on first encounters']):
    for j, m in enumerate(M):
        r = o[(o.analysis == analysis) & (o.model == m)].iloc[0]
        check('V', f'{analysis}, {m}', [m, str(int(r.hits_B)), str(int(r.hits_D)), f'{d2(r.delta_recall_pp)} [{minus(f"{r.lower_pp:.2f}")}, {minus(f"{r.upper_pp:.2f}")}]',
                                        f1(r.replaced_pct), f1(r.shuffled_replaced_pct), f1(r.conditional_replaced_pct)], rows[3 * k + j])

if bad:
    print(f'FAIL - {len(bad)} difference(s):'); [print('  ', b) for b in bad[:40]]; sys.exit(1)
print(f'PASS - {n_files} result files match expected/ and {cells} table cells match the paper (Tables II-V).')
