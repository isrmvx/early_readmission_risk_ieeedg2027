"""Cohort, patient-level split, preprocessing and the 15 fitted models (three classifiers x five feature sets).
Writes flow.csv, profile.csv, features.json, metrics.csv, the partition files and one score array per model and partition."""
from pathlib import Path
import zipfile,hashlib,json,os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='4'
import numpy as np,pandas as pd
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss
from xgboost import XGBClassifier
out=Path('results');out.mkdir(exist_ok=True)
assert hashlib.sha256(Path('uci.zip').read_bytes()).hexdigest()=='f82ac129da2ddd2299391ff6fbae3a6a58b3edcf59ac9d7bd480c00fe453112a'
d=pd.read_csv(zipfile.ZipFile('uci.zip').open('diabetic_data.csv'),keep_default_na=False)
assert d.encounter_id.is_unique and set(d.readmitted)=={'<30','>30','NO'}
flow=[]
def audit(name,a):
 flow.append([name,len(a),a.patient_nbr.nunique(),(a.readmitted=='<30').sum(),(a.readmitted=='<30').mean()])
audit('raw',d)
d.describe(include='all').T.assign(question_marks=d.eq('?').sum(),literal_None=d.eq('None').sum()).to_csv(out/'profile.csv')
for name,codes in [('after deaths',[11,19,20,21]),('after hospice',[13,14])]:
 d=d[~d.discharge_disposition_id.isin(codes)].copy();audit(name,d)
d=d[d.gender!='Unknown/Invalid'].reset_index(drop=True);audit('eligible',d)
def split(ix,size,seed):
 a,b=next(GroupShuffleSplit(n_splits=1,test_size=size,random_state=seed).split(ix,groups=d.patient_nbr.values[ix]))
 return ix[a],ix[b]
tr,other=split(np.arange(len(d)),.30,42);va,te=split(other,.5,43)
assert sum(d.iloc[x].patient_nbr.nunique() for x in (tr,va,te))==d.patient_nbr.nunique()
for n,i in zip(['train','validation','test'],[tr,va,te]):audit(n,d.iloc[i])
pd.DataFrame(flow,columns=['stage','encounters','patients','events','rate']).to_csv(out/'flow.csv',index=False)
print(flow,flush=True)
d.to_csv(out/'eligible.csv.gz',index=False,compression='gzip')
a='age gender admission_type_id admission_source_id discharge_disposition_id time_in_hospital'.split()
b=a+'number_inpatient number_outpatient number_emergency number_diagnoses diag_1 diag_2 diag_3'.split()
lab='num_lab_procedures A1Cresult max_glu_serum'.split()
med=['num_medications']+list(d.loc[:,'metformin':'diabetesMed'].columns)
sets=dict(A=a,B=b,C=b+lab,D=b+lab+med,Bmed=b+med)
(out/'features.json').write_text(json.dumps(sets,indent=2))
num='time_in_hospital number_inpatient number_outpatient number_emergency number_diagnoses num_lab_procedures num_medications'.split()
for f in ['diag_1','diag_2','diag_3']:d[f]=d[f].str[:3]
y=d.readmitted.eq('<30').astype(int).values
metrics=[]
for name,ix in [('validation',va),('test',te)]:
 np.savez(out/(name+'.npz'),y=y[ix],groups=pd.factorize(d.patient_nbr.iloc[ix])[0],tie=np.random.default_rng(45).permutation(len(ix)),index=ix)
np.save(out/'train.npy',tr)
for key,cols in sets.items():
 cat=[f for f in cols if f not in num]
 enc=ColumnTransformer([('cat',OneHotEncoder(handle_unknown='ignore',min_frequency=50),cat),('num',StandardScaler(),[f for f in cols if f in num])],sparse_threshold=1)
 X=enc.fit(d.iloc[tr][cols]).transform(d[cols]).astype('float32')
 for m,model in [('LR',LogisticRegression(C=1,solver='newton-cholesky',tol=1e-8,max_iter=1000)),('XGB',XGBClassifier(n_estimators=180,max_depth=4,learning_rate=.05,min_child_weight=10,tree_method='hist',n_jobs=4,random_state=42)),('RF',RandomForestClassifier(n_estimators=160,max_depth=16,min_samples_leaf=10,n_jobs=5,random_state=42))]:
  Xm=X.astype('float64') if m=='LR' else X  # LR is solved to convergence in double precision
  model.fit(Xm[tr],y[tr])
  for n,i in [('validation',va),('test',te)]:
   p=model.predict_proba(Xm[i])[:,1]
   np.save(out/f'{n}_{m}_{key}.npy',p)
   metrics.append([n,m,key,X.shape[1],roc_auc_score(y[i],p),average_precision_score(y[i],p),brier_score_loss(y[i],p)])
  print(metrics[-1],flush=True)
  pd.DataFrame(metrics,columns=['split','model','set','dimensions','auc','ap','brier']).to_csv(out/'metrics.csv',index=False)
