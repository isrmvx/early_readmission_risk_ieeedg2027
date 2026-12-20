"""Turnover baselines, one-discharge-per-patient analyses and split sensitivity.

Run after run.py and evaluate.py, from this directory:  python baselines.py
Uses the same preprocessing, hyper-parameters and tie rule as run.py / evaluate.py.

Outputs in results/:
  baseline_seed.csv      random forest refitted with seeds 42-51 (same data, same features)
  baseline_placebo.csv   B versus B plus the lab and medication block with rows shuffled, two schemes x 10 shuffles:
                           'shuffled'     rows permuted across all eligible encounters
                           'conditional'  rows permuted only within strata of similar encounters (see cond_strata)
  baseline_resample.csv  20 cluster-bootstrap resamples of the training patients
  one_per_patient.csv    B to D with one discharge per patient: models as fitted, and models refitted on first encounters
  splits.csv             20 additional patient splits (B, D and one fit per shuffling scheme in each)
  supplement.json        slot concentration, dependence kept by each shuffling scheme
  baselines_summary.json every figure quoted in the manuscript from the files above
"""
from pathlib import Path
import zipfile, json, itertools, time, os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import numpy as np, pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit, GroupKFold
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

R = Path('results'); t0 = time.time()
CAPS = [1, 5, 10, 20, 30]; MODELS = ['LR', 'RF', 'XGB']; SCHEMES = ['shuffled', 'conditional']
d = pd.read_csv(zipfile.ZipFile('uci.zip').open('diabetic_data.csv'), keep_default_na=False)
d = d[~d.discharge_disposition_id.isin([11, 19, 20, 21, 13, 14]) & (d.gender != 'Unknown/Invalid')].reset_index(drop=True)
sets = json.loads((R / 'features.json').read_text())
LM = [c for c in sets['D'] if c not in sets['B']]
num = 'time_in_hospital number_inpatient number_outpatient number_emergency number_diagnoses num_lab_procedures num_medications'.split()
for f in ['diag_1', 'diag_2', 'diag_3']: d[f] = d[f].str[:3]
y = d.readmitted.eq('<30').astype(int).values
ALL = np.arange(len(d))
def log(*a): print(*a, round(time.time() - t0), flush=True)

def split(ix, size, seed):
    a, b = next(GroupShuffleSplit(n_splits=1, test_size=size, random_state=seed).split(ix, groups=d.patient_nbr.values[ix]))
    return ix[a], ix[b]
def encode(frame, cols, tr):
    cat = [f for f in cols if f not in num]
    enc = ColumnTransformer([('cat', OneHotEncoder(handle_unknown='ignore', min_frequency=50), cat), ('num', StandardScaler(), [f for f in cols if f in num])], sparse_threshold=1)
    return enc.fit(frame.iloc[tr][cols]).transform(frame[cols]).astype('float32')
def fit_score(m, X, rows, te, seed=42):
    if m == 'LR': X = X.astype('float64'); model = LogisticRegression(C=1, solver='newton-cholesky', tol=1e-8, max_iter=1000)
    if m == 'XGB': model = XGBClassifier(n_estimators=180, max_depth=4, learning_rate=.05, min_child_weight=10, tree_method='hist', n_jobs=4, random_state=seed)
    if m == 'RF': model = RandomForestClassifier(n_estimators=160, max_depth=16, min_samples_leaf=10, n_jobs=5, random_state=seed)
    return model.fit(X[rows], y[rows]).predict_proba(X[te])[:, 1]
def cond_strata(tr, XBm):
    """Strata of similar encounters for the conditional shuffle: decile of the baseline (set B) risk x length of stay
    (1-2, 3-4, 5-7, 8+ days) x number of diagnoses (<=5, 6-8, 9+). The baseline risk is an XGBoost set-B score that never
    uses an encounter's own outcome: 5-fold cross-fitted by patient inside the training partition, fitted on the training
    partition for all other encounters."""
    score = np.empty(len(d)); rest = np.setdiff1d(ALL, tr)
    for a, b in GroupKFold(5).split(tr, groups=d.patient_nbr.values[tr]): score[tr[b]] = fit_score('XGB', XBm, tr[a], tr[b])
    score[rest] = fit_score('XGB', XBm, tr, rest)
    dec = pd.qcut(pd.Series(score).rank(method='first'), 10, labels=False).values
    return dec * 12 + np.digitize(d.time_in_hospital.values, [3, 5, 8]) * 3 + np.digitize(d.number_diagnoses.values, [6, 9]), score
def placebo_frame(seed, strata=None):
    """Lab and medication columns with whole rows permuted. Without strata: across all eligible encounters, which removes
    every relation of the block to the patient, the other predictors and the outcome. With strata: only among encounters
    of the same stratum, which keeps the relation of the block to the stratifying baseline variables."""
    rng = np.random.default_rng(seed)
    if strata is None: perm = rng.permutation(len(d))
    else:
        perm = ALL.copy()
        for s in np.unique(strata): idx = np.flatnonzero(strata == s); perm[idx] = rng.permutation(idx)
    f = d.copy(); f[LM] = d[LM].values[perm]; return f
def compare(pa, pb, yt, tie, tag):
    oa, ob = np.lexsort((tie, -pa)), np.lexsort((tie, -pb)); rows = []
    for q in CAPS:
        k = int(np.rint(len(yt) * q / 100)); a, b = set(oa[:k]), set(ob[:k])
        gi, go = int(yt[list(b - a)].sum()), int(yt[list(a - b)].sum())
        rows.append(dict(tag, capacity=q, k=k, hits_base=int(yt[oa[:k]].sum()), hits_ext=int(yt[ob[:k]].sum()), replacements=len(b - a),
                         replaced_pct=100 * len(b - a) / k, gained_events=gi, displaced_events=go, net_events=gi - go, delta_recall_pp=100 * (gi - go) / yt.sum()))
    return rows
def at10(pa, pb, yt, tie): return [r for r in compare(pa, pb, yt, tie, {}) if r['capacity'] == 10][0]
def boot(pa, pb, yt, g, tie, q=10, draws=1000, seed=1042):
    """Paired patient-cluster percentile interval for the recall difference, as in evaluate.py."""
    rng = np.random.default_rng(seed); m = g.max() + 1; oo = [np.lexsort((tie, -p)) for p in (pa, pb)]; out = []
    for _ in range(draws):
        w = np.bincount(rng.integers(m, size=m), minlength=m)[g]; k = int(np.rint(w.sum() * q / 100)); h = []
        for o in oo:
            wt = w[o]; cum = wt.cumsum(); j = cum.searchsorted(k); h.append((wt * yt[o]).cumsum()[j] - (cum[j] - k) * yt[o[j]])
        out.append((h[1] - h[0]) / np.sum(yt * w))
    return (100 * np.quantile(out, [.025, .975])).tolist()
def save(rows, name): f = pd.DataFrame(rows); f.to_csv(R / name, index=False); return f
def ms(x): return dict(mean=round(float(np.mean(x)), 2), sd=round(float(np.std(x, ddof=1)), 2), min=round(float(np.min(x)), 2), max=round(float(np.max(x)), 2), n=int(len(x)))

# ------------------------------------------------------------------ main split
tr, other = split(ALL, .30, 42); va, te = split(other, .5, 43)
z = np.load(R / 'test.npz'); assert np.array_equal(te, z['index']) and np.array_equal(tr, np.load(R / 'train.npy'))
yt, tie, g = z['y'], z['tie'], z['groups']; K = int(np.rint(len(yt) * .1))
XB, XD = encode(d, sets['B'], tr), encode(d, sets['D'], tr)
main = {(m, s): np.load(R / f'test_{m}_{s}.npy') for m in MODELS for s in 'BD'}
for m in MODELS:   # this script must reproduce run.py before anything else is trusted
    for s, X in [('B', XB), ('D', XD)]:
        assert np.abs(fit_score(m, X, tr, te) - main[m, s]).max() < 1e-6, (m, s)
log('baselines.py reproduces the run.py scores for B and D')

# seed-only baseline (random forest)
P = {(s, seed): fit_score('RF', X, tr, te, seed) for s, X in [('B', XB), ('D', XD)] for seed in range(42, 52)}
rows = []
for seed in range(42, 52): rows += compare(P['B', seed], P['D', seed], yt, tie, dict(kind='B to D, same seed', seed_1=seed, seed_2=seed))
for s in 'BD':
    for i, j in itertools.combinations(range(42, 52), 2): rows += compare(P[s, i], P[s, j], yt, tie, dict(kind=f'{s} to {s}, different seed', seed_1=i, seed_2=j))
seedf = save(rows, 'baseline_seed.csv'); log('seed baseline done')

# shuffled-field baselines: unconditional and conditional
strata, base_risk = cond_strata(tr, XB)
sup = {'strata': dict(n=int(len(np.unique(strata))), median_size=int(np.median(np.bincount(strata)[np.bincount(strata) > 0])), min_size=int(np.bincount(strata)[np.bincount(strata) > 0].min()))}
def dependence(frame):
    """How much of the relation between the added block and the baseline fields a frame keeps."""
    med, lab = frame.num_medications.values.astype(float), frame.num_lab_procedures.values.astype(float); a1c = (frame.A1Cresult != 'None').values.astype(float)
    c = lambda u, v: round(float(np.corrcoef(u, v)[0, 1]), 3)
    return dict(medications_vs_length_of_stay=c(med, d.time_in_hospital.values), medications_vs_diagnoses=c(med, d.number_diagnoses.values), lab_procedures_vs_length_of_stay=c(lab, d.time_in_hospital.values),
                medications_vs_baseline_risk=c(med, base_risk), hba1c_recorded_vs_baseline_risk=c(a1c, base_risk),
                medications_vs_outcome=c(med, y))
frames = {('shuffled', rep): placebo_frame(500 + rep) for rep in range(10)}; frames.update({('conditional', rep): placebo_frame(600 + rep, strata) for rep in range(10)})
sup['dependence'] = dict(original=dependence(d), shuffled=dependence(frames['shuffled', 0]), conditional=dependence(frames['conditional', 0]))
rows = []; PL = {}
for (scheme, rep), fr in frames.items():
    XP = encode(fr, sets['D'], tr)
    for m in MODELS:
        PL[scheme, m, rep] = fit_score(m, XP, tr, te); rows += compare(main[m, 'B'], PL[scheme, m, rep], yt, tie, dict(scheme=scheme, model=m, shuffle=rep))
plac = save(rows, 'baseline_placebo.csv'); log('shuffled-field baselines done')

# training-sample baseline: cluster bootstrap of training patients, same resample for B and D
codes = pd.factorize(d.patient_nbr.values[tr])[0]; order = np.argsort(codes, kind='stable'); starts = np.r_[0, np.cumsum(np.bincount(codes))]
rows = []; S = {}
for rep in range(20):
    pick = np.random.default_rng(900 + rep).integers(0, len(starts) - 1, len(starts) - 1)
    rws = tr[np.concatenate([order[starts[i]:starts[i + 1]] for i in pick])]
    for m in MODELS:
        S[m, 'B', rep], S[m, 'D', rep] = fit_score(m, XB, rws, te), fit_score(m, XD, rws, te)
        rows += compare(S[m, 'B', rep], S[m, 'D', rep], yt, tie, dict(model=m, kind='B to D, same resample', r1=rep, r2=rep))
for m in MODELS:
    for i in range(0, 20, 2): rows += compare(S[m, 'B', i], S[m, 'B', i + 1], yt, tie, dict(model=m, kind='B to B, different resample', r1=i, r2=i + 1))
res = save(rows, 'baseline_resample.csv'); log('resample baseline done')

# ------------------------------------------------------------------ one discharge per patient
def first_per_patient(rows_):
    """Encounter with the lowest identifier for each patient (proxy for the first recorded visit)."""
    f = pd.DataFrame({'p': d.patient_nbr.values[rows_], 'e': d.encounter_id.values[rows_], 'r': rows_}).sort_values('e').groupby('p').head(1)
    return np.sort(f.r.values)
def analyse(tag, pB, pD, PU, PC, yy, tt, draws=2000):
    r = at10(pB, pD, yy, tt); lo, hi = boot(pB, pD, yy, np.arange(len(yy)), tt, draws=draws)
    return dict(tag, n=len(yy), k=r['k'], events=int(yy.sum()), hits_B=r['hits_base'], hits_D=r['hits_ext'], net_events=r['net_events'], delta_recall_pp=r['delta_recall_pp'], lower_pp=lo, upper_pp=hi,
                replaced_pct=r['replaced_pct'], shuffled_replaced_pct=float(np.mean([at10(pB, p, yy, tt)['replaced_pct'] for p in PU])), conditional_replaced_pct=float(np.mean([at10(pB, p, yy, tt)['replaced_pct'] for p in PC])))
pos = {r: i for i, r in enumerate(te)}; te1 = first_per_patient(te); sub = np.array([pos[r] for r in te1]); rows = []
for m in MODELS:   # (a) models as fitted on all encounters, evaluated on first encounters
    rows.append(analyse(dict(analysis='first encounter, models as fitted', model=m), main[m, 'B'][sub], main[m, 'D'][sub], [PL['shuffled', m, r][sub] for r in range(10)], [PL['conditional', m, r][sub] for r in range(10)], yt[sub], tie[sub]))
rng = np.random.default_rng(321); draws = []
for k_ in range(100):   # (b) one random encounter per patient, models as fitted
    perm = rng.permutation(len(g)); sb = np.sort(perm[np.unique(g[perm], return_index=True)[1]])
    for m in MODELS:
        r = at10(main[m, 'B'][sb], main[m, 'D'][sb], yt[sb], tie[sb])
        draws.append(dict(draw=k_, model=m, delta_recall_pp=r['delta_recall_pp'], replaced_pct=r['replaced_pct'], net_events=r['net_events'],
                          shuffled_replaced_pct=np.mean([at10(main[m, 'B'][sb], PL['shuffled', m, q][sb], yt[sb], tie[sb])['replaced_pct'] for q in range(3)]),
                          conditional_replaced_pct=np.mean([at10(main[m, 'B'][sb], PL['conditional', m, q][sb], yt[sb], tie[sb])['replaced_pct'] for q in range(3)])))
draws = save(draws, 'one_per_patient_random.csv')
tr1 = first_per_patient(tr); y1, tie1 = y[te1], tie[sub]   # (c) models refitted on first encounters only
XB1, XD1 = encode(d, sets['B'], tr1), encode(d, sets['D'], tr1); XP1 = {k_: encode(fr, sets['D'], tr1) for k_, fr in frames.items()}
for m in MODELS:
    rows.append(analyse(dict(analysis='first encounter, models refitted on first encounters', model=m), fit_score(m, XB1, tr1, te1), fit_score(m, XD1, tr1, te1),
                        [fit_score(m, XP1['shuffled', r], tr1, te1) for r in range(10)], [fit_score(m, XP1['conditional', r], tr1, te1) for r in range(10)], y1, tie1))
opp = save(rows, 'one_per_patient.csv'); log('one-per-patient analyses done')

# supplement: slot concentration
per = pd.Series(g).value_counts()
sup['test'] = dict(patients=int(len(per)), patients_2plus=int((per > 1).sum()), pct_patients_2plus=round(100 * (per > 1).mean(), 1), pct_encounters_from_2plus=round(100 * per[per > 1].sum() / len(g), 1))
n_enc = d.groupby('patient_nbr').patient_nbr.transform('size').values
sup['cohort'] = dict(rate_multi=round(100 * y[n_enc > 1].mean(), 1), rate_single=round(100 * y[n_enc == 1].mean(), 1))
sup['first_encounter'] = dict(train_n=int(len(tr1)), train_events=int(y[tr1].sum()), test_n=int(len(te1)), test_events=int(y1.sum()), test_rate=round(100 * float(y1.mean()), 2))
for m in MODELS:
    c = pd.Series(g[np.lexsort((tie, -main[m, 'D']))[:K]]).value_counts()
    sup[m] = dict(D_list_patients=int(len(c)), patients_2plus_slots=int((c > 1).sum()), slots_held_by_them=int(c[c > 1].sum()), pct_slots_held_by_them=round(100 * float(c[c > 1].sum()) / K, 1), max_slots=int(c.max()))
(R / 'supplement.json').write_text(json.dumps(sup, indent=1))

# ------------------------------------------------------------------ additional patient splits
rows = []
for s in range(100, 120):
    tr2, oth = split(ALL, .30, s); _, te2 = split(oth, .5, s + 1000)
    y2 = y[te2]; tie2 = np.random.default_rng(45).permutation(len(te2)); g2 = pd.factorize(d.patient_nbr.values[te2])[0]
    X = dict(B=encode(d, sets['B'], tr2), D=encode(d, sets['D'], tr2)); st2, _ = cond_strata(tr2, X['B'])
    X['P'] = encode(placebo_frame(700 + s), sets['D'], tr2); X['C'] = encode(placebo_frame(800 + s, st2), sets['D'], tr2)
    for m in MODELS:
        p = {k_: fit_score(m, X[k_], tr2, te2) for k_ in 'BDPC'}
        r, pl, pc = at10(p['B'], p['D'], y2, tie2), at10(p['B'], p['P'], y2, tie2), at10(p['B'], p['C'], y2, tie2); lo, hi = boot(p['B'], p['D'], y2, g2, tie2)
        rows.append(dict(split_seed=s, model=m, n_test=len(te2), events=int(y2.sum()), prevalence_pct=100 * y2.mean(), hits_B=r['hits_base'], hits_D=r['hits_ext'], net_events=r['net_events'],
                         delta_recall_pp=r['delta_recall_pp'], lower_pp=lo, upper_pp=hi, replaced_pct=r['replaced_pct'], placebo_replaced_pct=pl['replaced_pct'], placebo_net_events=pl['net_events'],
                         conditional_replaced_pct=pc['replaced_pct'], conditional_net_events=pc['net_events'], auc_B=roc_auc_score(y2, p['B']), auc_D=roc_auc_score(y2, p['D'])))
    log('split', s, [(r_['model'], r_['net_events']) for r_ in rows[-3:]]); sp = save(rows, 'splits.csv')

# ------------------------------------------------------------------ summary of quoted figures
ch = pd.read_csv(R / 'changes.csv').query('split=="test" and base=="B" and extended=="D"')
S_ = {'main_replaced_pct': {m: {int(q): round(100 * (1 - v), 2) for q, v in ch[ch.model == m][['capacity', 'overlap']].values} for m in MODELS}}
for sc in SCHEMES:
    S_[f'{sc}_replaced_pct'] = {m: {q: ms(plac.query('scheme==@sc and model==@m and capacity==@q').replaced_pct) for q in CAPS} for m in MODELS}
    S_[f'{sc}_net_events_10'] = {m: ms(plac.query('scheme==@sc and model==@m and capacity==10').net_events) for m in MODELS}
    S_[f'excess_over_{sc}_10'] = {m: round(S_['main_replaced_pct'][m][10] - S_[f'{sc}_replaced_pct'][m][10]['mean'], 2) for m in MODELS}
S_['rf_seed'] = {k_: {q: ms(seedf.query('kind==@k_ and capacity==@q').replaced_pct) for q in CAPS} for k_ in seedf.kind.unique()}
t = seedf.query('kind=="B to D, same seed" and capacity==10')
S_['rf_seed_10'] = dict(hits_B=sorted(t.hits_base.tolist()), hits_D=sorted(t.hits_ext.tolist()), net=t.net_events.tolist(), net_summary=ms(t.net_events), positive=int((t.net_events > 0).sum()))
S_['resample_10'] = {m: {k_: dict(replaced_pct=ms(v.replaced_pct), net_events=ms(v.net_events), delta_recall_pp=ms(v.delta_recall_pp)) for k_, v in res.query('model==@m and capacity==10').groupby('kind')} for m in MODELS}
S_['one_per_patient'] = opp.round(2).to_dict('records')
S_['one_per_patient_random'] = {m: {c: ms(v[c]) for c in ['delta_recall_pp', 'replaced_pct', 'shuffled_replaced_pct', 'conditional_replaced_pct', 'net_events']} | dict(positive=int((v.net_events > 0).sum())) for m, v in draws.groupby('model')}
S_['splits'] = {m: dict(delta_recall_pp=ms(v.delta_recall_pp), net_events=ms(v.net_events), replaced_pct=ms(v.replaced_pct), placebo_replaced_pct=ms(v.placebo_replaced_pct), conditional_replaced_pct=ms(v.conditional_replaced_pct),
                        excess_pct=ms(v.replaced_pct - v.placebo_replaced_pct), excess_positive=int((v.replaced_pct > v.placebo_replaced_pct).sum()),
                        excess_conditional_pct=ms(v.replaced_pct - v.conditional_replaced_pct), excess_conditional_positive=int((v.replaced_pct > v.conditional_replaced_pct).sum()),
                        positive=int((v.net_events > 0).sum()), negative=int((v.net_events < 0).sum()), zero=int((v.net_events == 0).sum()),
                        intervals_excluding_zero=int(((v.lower_pp > 0) | (v.upper_pp < 0)).sum()), d_auc=dict(mean=round(float((v.auc_D - v.auc_B).mean()), 4), sd=round(float((v.auc_D - v.auc_B).std(ddof=1)), 4), positive=int((v.auc_D > v.auc_B).sum())),
                        auc_B=round(float(v.auc_B.mean()), 4), auc_D=round(float(v.auc_D.mean()), 4)) for m, v in sp.groupby('model')}
S_['splits']['prevalence_pct'] = ms(sp.drop_duplicates('split_seed').prevalence_pct)
(R / 'baselines_summary.json').write_text(json.dumps(S_, indent=1))
log('done')
