"""Capture at five capacities, list changes between feature sets, calibration groups and paired patient-bootstrap intervals.
Reads the scores written by run.py; writes capacity.csv, changes.csv, calibration.csv and paired_bootstrap.csv."""
from pathlib import Path
import numpy as np,pandas as pd
r=Path('results')
sets=['A','B','C','D','Bmed'];models=['LR','RF','XGB'];caps=np.array([1,5,10,20,30])
rows=[];pair=[];cal=[];ci=[]
for split in ['validation','test']:
 z=np.load(r/f'{split}.npz'); y=z['y'];g=z['groups'];n=len(y); m=g.max()+1
 K=np.rint(n*caps/100).astype(int)
 for model in models:
  order={}
  for key in sets:
   p=np.load(r/f'{split}_{model}_{key}.npy')
   assert np.isfinite(p).all() and len(p)==n
   o=order[key]=np.lexsort((z['tie'],-p))
   for dec,h in enumerate(np.split(o,np.rint(n*np.arange(1,10)/10).astype(int))[::-1],1):
    cal.append([split,model,key,dec,len(h),p[h].mean(),y[h].mean()])
   for cap,k in zip(caps,K):
    t=y[o[:k]].sum()
    rows.append([split,model,key,cap,k,t,t/k,t/y.sum(),t/k/y.mean(),len(np.unique(g[o[:k]]))])
  contrasts=[('A','B'),('B','C'),('C','D'),('B','D'),('B','Bmed'),('Bmed','D')]
  for a,b in contrasts:
   for cap,k in zip(caps,K):
    left,right=set(order[a][:k]),set(order[b][:k])
    add=y[list(right-left)].sum();drop=y[list(left-right)].sum()
    pair.append([split,model,a,b,cap,k,len(left&right)/k,len(left&right)/len(left|right),len(right-left),add,drop,add-drop,1000*(add-drop)/k])
  if split!='test':continue
  rng=np.random.default_rng(1042);boot=[]
  for _ in range(1000):
   w=np.bincount(rng.integers(m,size=m),minlength=m)[g]
   ks=np.rint(w.sum()*caps/100).astype(int)
   hits=[]
   for key in sets:
    o=order[key];wt=w[o];cum=wt.cumsum();j=cum.searchsorted(ks)
    hits.append((wt*y[o]).cumsum()[j]-(cum[j]-ks)*y[o[j]])
   boot.append(np.array(hits)/np.sum(y*w))
  boot=np.array(boot)
  for a,b in contrasts:
   diff=boot[:,sets.index(b)]-boot[:,sets.index(a)]
   actual=(y[order[b]].cumsum()[K-1]-y[order[a]].cumsum()[K-1])/y.sum()
   for cap,v,lo,hi in zip(caps,actual,*np.quantile(diff,[.025,.975],axis=0)):
    ci.append([model,a,b,cap,v,lo,hi])
def save(data,cols,name):
 f=pd.DataFrame(data,columns=cols.split());f.to_csv(r/(name+'.csv'),index=False);return f
c=save(rows,'split model features capacity k events precision recall lift distinct_patients','capacity')
s=save(pair,'split model base extended capacity k overlap jaccard replacements gained_events displaced_events net_events net_per_1000','changes')
h=save(cal,'split model features decile n predicted observed','calibration')
u=save(ci,'model base extended capacity delta_recall lower upper','paired_bootstrap')
print(u.query('capacity==10 and base=="B" and extended=="D"'))
