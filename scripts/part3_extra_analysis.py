"""Part 3 extra analysis: spatial ablation, errors by season/station, KNN stability.
Run after scripts/run_part3.py:  python scripts/part3_extra_analysis.py
"""
import os
from pathlib import Path
os.chdir(Path(__file__).resolve().parent.parent)
import sys,json,numpy as np,pandas as pd
sys.path.insert(0,'.')
from src.splits import load_shared_folds
from src.huber import config as C
from src.huber.data import load_data
from src.huber.model import make_pipeline,inner_splits,metrics,bootstrap_ci
from src.huber.part3.ablation_analysis import FAMILIES
df,F=load_data(); y=df.pm25.to_numpy()
def ev(cols):
    out=[]
    for tr,va in load_shared_folds('spatial'):
        d=df.iloc[tr]; X=d[cols]; t=y[tr]; sp=inner_splits(d,'spatial')
        best=min((np.mean([metrics(t[b],make_pipeline(e,a).fit(X.iloc[a_],t[a_]).predict(X.iloc[b]))['RMSE'] for a_,b in sp]),e,a) for e in C.EPSILON_GRID for a in C.ALPHA_GRID)
        out.append(metrics(y[va],make_pipeline(best[1],best[2]).fit(X,t).predict(df[cols].iloc[va]))['RMSE'])
    return np.array(out)
full=ev(F); print('full',full.mean(),full.std(ddof=1))
rows=[['Full model',full.mean(),full.std(ddof=1),0,0,0,0]]
for n,drop in FAMILIES.items():
    r=ev([f for f in F if f not in drop]); d=r-full; lo,hi=bootstrap_ci(d)
    rows.append(['Without '+n,r.mean(),r.std(ddof=1),d.mean(),lo,hi,int((d>0).sum())])
s=pd.DataFrame(rows,columns='variant rmse std delta lo hi worse'.split()); s.to_csv('results/G3/part3/ablation_spatial.csv',index=False); print(s.to_string())
p=pd.read_csv('results/G3/predictions_cv.csv'); p=p[p.scheme=='temporal']
p=p.join(df.set_index('row_id')[['date','sensor_name']],on='row_id'); 
assert np.allclose(p.y_true,y[p.row_id])
p=p[p.fold!=3]; p['e']=p.y_pred-p.y_true; p.to_csv('results/G3/part3/temporal_predictions_compliant.csv',index=False)
p['season']=p.date.dt.month%12//3
g=lambda k:p.groupby(k).e.agg(n='size',rmse=lambda e:np.sqrt((e**2).mean()),mae=lambda e:e.abs().mean(),bias='mean')
print(g('season'));st=g('sensor_name');print(len(st),st.rmse.median(),st.sort_values('rmse').tail(6))
lv=pd.cut(p.y_true,[0,10,25,50,1e9],right=False);print(g(lv))
q=np.sort(p.e**2)[::-1];print(len(p),q[:int(.003*len(p))].sum()/q.sum(),(y[~np.isnan(y)]>25).mean(),(y>50).mean())
a=pd.read_csv('results/G3/part3/ablation_folds.csv')
for n,x in a.groupby('variant',sort=False):
    f=a[a.variant=='Full model'].set_index('fold').RMSE; x=x.set_index('fold').RMSE; c=[0,1,2,4]; d=(x-f)[c]
    print(n,'|',x[c].mean(),x[c].std(),d.mean(),bootstrap_ci(d.to_numpy()),int((d>1e-9).sum()),'| all5',x.mean(),x.std())
r=pd.read_csv('results/G3/results.csv');print(r.columns.tolist());print(r.groupby(['model','scheme']).mean(numeric_only=True).T.to_string())
c=pd.read_csv('results/G3/part3/comparisons.csv');print(c[c.scheme.isin(['temporal_gap1_only','temporal','spatial'])][['model_a','model_b','scheme','metric','mean_diff_a_minus_b','ci95_low','ci95_high','p_wilcoxon_holm','p_permutation_holm','effect_size_r','rank_biserial']].to_string())

# KNN stability condition: gas-to-predictor correlations across temporal training folds
gas=['NO2_lag_1','CO_lag_1','O3_lag_1'];others=[f for f in F if not f.endswith('_missing')]
C_={k:df[others].iloc[tr].corr().loc[gas] for k,(tr,va) in enumerate(load_shared_folds('temporal'))}
out=[]
for k,m in C_.items():
    for gname in gas:
        for f in others:
            if f!=gname: out.append([k,gname,f,m.loc[gname,f],int(df[gname].iloc[load_shared_folds('temporal')[k][0]].notna().sum())])
o=pd.DataFrame(out,columns='fold gas predictor corr n_gas'.split());o.to_csv('results/G3/part3/knn_stability.csv',index=False)
print(o.groupby('fold').agg(n=('n_gas','max'),defined=('corr','count')))
w=o.pivot_table(index=['gas','predictor'],columns='fold',values='corr').dropna();r=w.max(axis=1)-w.min(axis=1)
print(w.columns.tolist(),len(w),r.median(),r.max(),r.idxmax(),int((r>0.2).sum()),int(((w>0).any(axis=1)&(w<0).any(axis=1)&(r>0.1)).sum()))
