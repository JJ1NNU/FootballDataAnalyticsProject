import numpy as np, pandas as pd, pickle
from pygam import LogisticGAM, s
from common import ang, PY
df=pd.read_parquet('pshot_labels.parquet')
df['X']=(120-df.sx)*105/120; df['Y']=(df.sy-40)*68/80
df['dist']=np.hypot(df.X,df.Y); df['ang']=ang(df.X.values,df.Y.values)
print('n',len(df),'matches',df.match_id.nunique())
for v in 'ab': print(v,'pos',df['y_'+v].sum(),'rate',df['y_'+v].mean())
print('disagree',(df.y_a!=df.y_b).sum(), pd.crosstab(df.y_a,df.y_b))
print('rho_pshot (p99 dist)',np.percentile(df.dist,99))
for v in 'ab':
    r=df['reason_'+v].str.replace(r'^(oolist|other_touch)_.*',lambda m:m.group(1),regex=True).value_counts(); print(v,r.to_string())
# label change detail
ch=df[df.y_a!=df.y_b]; print(ch.reason_b.value_counts().head(10).to_string())
D=np.array([10,20,30,40.]); A=2*np.arctan(PY/D)
X=df[['dist','ang']].values; res={}
LAM=np.logspace(-3,3,11)
for v in 'ab':
    y=df['y_'+v].values
    for kind in ['default','grid']:
        m=LogisticGAM(s(0)+s(1))
        m.fit(X,y) if kind=='default' else m.gridsearch(X,y,lam=LAM,progress=False)
        res[(v,kind)]=m.predict_proba(np.c_[D,A]); print(v,kind,[t.lam for t in m.terms][:2],round(m.statistics_['edof'],2))
out=pd.DataFrame({f'{v}_{k}':p for (v,k),p in res.items()},index=D)
out['ratio_b_over_a_grid']=out.b_grid/out.a_grid
print(out.to_string())
for lo,hi in [(8,12),(18,22),(28,32),(38,42)]:
    q=df[(df.dist>=lo)&(df.dist<hi)&(df.Y.abs()<5)]; print(lo,hi,len(q),q.y_a.mean().round(4),q.y_b.mean().round(4))
