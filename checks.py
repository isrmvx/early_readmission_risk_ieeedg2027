"""Consistency checks on the saved scores and two post hoc analyses with the fitted models: discharges to home
(draw -1) and 100 draws of one encounter per patient (draws 0-99). Writes sensitivity.csv."""
import numpy as np,pandas as pd
from pathlib import Path
r=Path('results'); z=np.load(r/'test.npz');y=z['y'];g=z['groups']
d=pd.read_csv(r/'eligible.csv.gz',keep_default_na=False)
ix=z['index'];test=d.iloc[ix]
assert np.array_equal(y,test.readmitted.eq('<30').astype(int))
ids=[set(d.patient_nbr.iloc[q]) for q in [ix,np.load(r/'train.npy'),np.load(r/'validation.npz')['index']]]
assert sum(map(len,ids))==len(set.union(*ids))==69987
cap=pd.read_csv(r/'capacity.csv').query('split=="test"')
scores={}
for row in cap.itertuples():
 p=scores[row.model,row.features]=np.load(r/f'test_{row.model}_{row.features}.npy')
 idx=np.lexsort((z['tie'],-p))[:row.k]
 assert y[idx].sum()==row.events and np.isclose(row.recall,row.events/y.sum())
rng=np.random.default_rng(143)
rows=[]
for rep in range(-1,100):
 if rep==-1: sub=np.flatnonzero(test.discharge_disposition_id.isin([1,6,8]))
 else:
  perm=rng.permutation(len(g));sub=perm[np.unique(g[perm],return_index=True)[1]]
  assert len(set(g[sub]))==len(sub)==10499
 k=round(len(sub)*.1)
 for model in ['LR','RF','XGB']:
  counts=[]
  for key in ['B','D']:
   ind=sub[np.lexsort((z['tie'][sub],-scores[model,key][sub]))[:k]]
   counts.append(y[ind].sum())
  rows.append([rep,model,len(sub),k,y[sub].sum(),*counts,100*(counts[1]-counts[0])/y[sub].sum()])
f=pd.DataFrame(rows,columns='draw model encounters k events captured_B captured_D delta_recall_pp'.split())
f.to_csv(r/'sensitivity.csv',index=False)
print(f.head(3),f.query('draw>=0').groupby('model').delta_recall_pp.agg(['mean','median','min','max']))
