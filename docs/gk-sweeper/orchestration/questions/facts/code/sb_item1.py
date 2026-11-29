import numpy as np, pandas as pd, pickle, time, json
from pygam import LogisticGAM, s
from sklearn.model_selection import GroupKFold
from sklearn.metrics import log_loss, brier_score_loss
from common import *
f=load(); d=f[f['set']].reset_index(drop=True)
X=d[['dist','ang']].values; y=d.goal.values; g=d.match_id.values
LAM=np.logspace(-3,3,11)
def fit(kind,X,y):
    m=LogisticGAM(s(0)+s(1))
    if kind=='default': m.fit(X,y)
    else: m.gridsearch(X,y,lam=LAM,progress=False)
    return m
out={}
gkf=GroupKFold(5,shuffle=True,random_state=2026)
oof={k:np.zeros(len(y)) for k in ['default','grid']}; lams=[]
for i,(tr,te) in enumerate(gkf.split(X,y,g)):
    for k in oof:
        m=fit(k,X[tr],y[tr]); oof[k][te]=m.predict_proba(X[te])
        if k=='grid': lams.append([float(t.lam[0]) for t in m.terms if hasattr(t,'lam') and t.lam is not None and len(t.lam)][:2])
xg=np.clip(d.xg.values,1e-6,1-1e-6)
fold=np.zeros(len(y),int)
for i,(tr,te) in enumerate(gkf.split(X,y,g)): fold[te]=i
res=[]
for name,p in [('default',oof['default']),('grid',oof['grid']),('statsbomb_xg',xg)]:
    ll=[log_loss(y[fold==i],p[fold==i],labels=[0,1]) for i in range(5)]
    br=[brier_score_loss(y[fold==i],p[fold==i]) for i in range(5)]
    res.append(dict(model=name,logloss_pooled=log_loss(y,p),brier_pooled=brier_score_loss(y,p),logloss_fold_mean=np.mean(ll),logloss_fold_sd=np.std(ll,ddof=1),brier_fold_mean=np.mean(br),brier_fold_sd=np.std(br,ddof=1)))
print(pd.DataFrame(res).to_string()); print('fold grid lams',lams)
full={k:fit(k,X,y) for k in ['default','grid']}
for k,m in full.items():
    print(k,'lam',[t.lam for t in m.terms][:2],'edof',round(m.statistics_['edof'],2),'UBRE',m.statistics_['UBRE'],'AIC',m.statistics_['AIC'])
D=np.array([20,30,34.0436,40]); A=2*np.arctan(PY/D)
P={k:m.predict_proba(np.c_[D,A]) for k,m in full.items()}
print(pd.DataFrame(dict(dist=D,angle_deg=np.degrees(A),default=P['default'],grid=P['grid'],diff=P['grid']-P['default'],ratio=P['grid']/P['default'])).to_string())
# frontal shots near these distances: empirical
for lo,hi in [(18,22),(28,32),(32,36),(38,42)]:
    q=d[(d.dist>=lo)&(d.dist<hi)&(d.Y.abs()<5)]; print(lo,hi,len(q),q.goal.mean().round(4),q.xg.mean().round(4))
pickle.dump(full,open('xgset_models.pkl','wb'))
