# informational only: c beyond the plan range, and w at the grid max
import numpy as np
exec(open('item5.py').read().split("C=np.round")[0])
from scipy.optimize import minimize
xs=xgs('a')
def LL(c,s):
    z=(tn-ta-c)/s; z0=(-ta-c)/s
    w=np.clip((expit(z)-expit(z0))/np.maximum(expit(-z0),1e-9),0,1)
    p=np.clip((1-w)*xs+w*xe,1e-12,1-1e-12); return (xlogy(y,p)+xlogy(1-y,1-p)).sum(),w
for c in [-2,-2.5,-3,-4,-6,-10]:
    best=max((LL(c,s)[0],s) for s in np.arange(0.05,3.01,0.05)); print('c',c,'best s_w',round(best[1],2),'LL',round(best[0],3))
L,w=LL(-2.0,0.6); print('w at (-2,0.6): mean',w.mean().round(3),'quantiles',np.quantile(w,[.1,.25,.5,.75,.9]).round(3))
print('t_need s quantiles',np.quantile(tn,[.1,.5,.9]).round(3),'t_avail',np.quantile(ta,[.1,.5,.9]).round(3))
print('xg_set mean',xs.mean().round(4),'xg_empty mean',xe.mean().round(4),'goal rate',y.mean().round(4))
