"""Export the main comparison to spreadsheet-readable CSV files."""
import numpy as np, pandas as pd
from pathlib import Path
r=Path('results')
z=np.load(r/'test.npz')
d=pd.read_csv(r/'eligible.csv.gz',keep_default_na=False).iloc[z['index']].reset_index(drop=True)
out=d[['encounter_id','patient_nbr','readmitted']].copy()
out['event']=z['y']
k=round(len(d)*.1)
rows=[]
for m in ['LR','RF','XGB']:
 for s in ['A','B','C','Bmed','D']:
  p=np.load(r/f'test_{m}_{s}.npy')
  rank=np.lexsort((z['tie'],-p)).argsort()+1
  out[m+'_'+s+'_score']=p
  out[m+'_'+s+'_rank']=rank
 b=out[m+'_B_rank']<=k
 e=out[m+'_D_rank']<=k
 out[m+'_B_to_D']=np.select([b&e,b&~e,e&~b],['both','removed','added'],default='neither')
 hits=lambda mask:int(out.event[mask].sum())
 rows.append([m,k,hits(b),hits(e),int((b&e).sum()),int((e&~b).sum()),hits(e&~b),hits(b&~e),hits(e)-hits(b),100*(hits(e)-hits(b))/out.event.sum()])
out.to_csv(r/'review_test.csv',index=False)
pd.DataFrame(rows,columns='model slots hits_B hits_D shared_slots replaced_slots gained_events displaced_events net_events recall_change_pp'.split()).to_csv(r/'review_summary.csv',index=False)
