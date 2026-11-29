import numpy as np, pandas as pd, statsmodels.api as sm, pickle
from sklearn.linear_model import LogisticRegression
from common import *
f=load(); d=f[f['empty']]
x=d.dist.values; y=d.goal.values
r=sm.Logit(y,sm.add_constant(x)).fit(disp=0)
print(r.summary2().tables[1]); print('converged',r.mle_retvals['converged'])
lr=LogisticRegression().fit(x[:,None],y)
print('sk C=1: a',lr.intercept_[0],'b',lr.coef_[0,0])
D=np.array([30,40,50,60,64.8947])
p1=r.predict(sm.add_constant(D)); p2=lr.predict_proba(D[:,None])[:,1]
print(pd.DataFrame(dict(dist=D,statsmodels=p1,sklearn_C1=p2,diff=p2-p1,rel=(p2-p1)/p1)).to_string())
print('dist summary',np.median(x),(x>40).sum(),(x>50).sum(),(x>60).sum())
for lo,hi in [(25,35),(35,45),(45,55),(55,70)]:
    q=d[(d.dist>=lo)&(d.dist<hi)]; print(lo,hi,len(q),q.goal.sum())
pickle.dump(dict(a=r.params[0],b=r.params[1]),open('xgempty.pkl','wb'))
