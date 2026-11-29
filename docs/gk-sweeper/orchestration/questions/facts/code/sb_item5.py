import numpy as np, pandas as pd, pickle
from scipy.special import expit, xlogy
from common import load
from geom import dist_A
f=load(); M=f[f['M']]; E=M[M.match_id%2==0]
print('M',len(M),'even',len(E),E.goal.sum(),'odd',len(M)-len(E))
gam=pickle.load(open('xgset_models.pkl','rb'))['grid']; emp=pickle.load(open('xgempty.pkl','rb'))
RS,RE=34.043584434741476,64.89471861261254
rx,ry,gx,gy=E.X.values,E.Y.values,E.GX.values,E.GY.values; R=np.hypot(rx,ry); y=E.goal.values
from common import ang
def xgs(ver):
    o=R>RS
    if ver=='a': dd,aa=np.minimum(R,RS),ang(rx,ry)
    elif ver=='b': dd=np.minimum(R,RS); aa=np.where(o,ang(rx*RS/R,ry*RS/R),ang(rx,ry))
    else: dd,aa=R,ang(rx,ry)  # no extrapolation rule
    return gam.predict_proba(np.c_[dd,aa])
xe=np.where(R>RE,0,expit(emp['a']+emp['b']*R))
tn=dist_A(gx,gy,rx,ry)/5; ta=R/20
print('t_need==0 share',(tn==0).mean(),'dist>rho_set',(R>RS).sum(),'max dist',R.max())
C=np.round(np.arange(-2,2.0001,0.05),2); S=np.round(np.arange(0.05,1.5001,0.05),2)
def surf(xs):
    L=np.empty((len(C),len(S)))
    for i,c in enumerate(C):
        for j,s in enumerate(S):
            z=(tn-ta-c)/s; z0=(-ta-c)/s
            w=(expit(z)-expit(z0))/np.maximum(expit(-z0),1e-9); w=np.clip(w,0,1)
            p=np.clip((1-w)*xs+w*xe,1e-12,1-1e-12)
            L[i,j]=(xlogy(y,p)+xlogy(1-y,1-p)).sum()
    return L
for ver in ['a','b','none']:
    xs=xgs(ver); L=surf(xs); i,j=np.unravel_index(L.argmax(),L.shape)
    reg=L>=L.max()-2; ci=np.where(reg.any(1))[0]; sj=np.where(reg.any(0))[0]
    L0=(xlogy(y,xs)+xlogy(1-y,1-xs)).sum()
    print(f'[{ver}] max LL {L.max():.3f} at c={C[i]} s_w={S[j]}; c_boundary={C[i] in (C[0],C[-1])} s_boundary={S[j] in (S[0],S[-1])}')
    print(f'   region LL>=max-2: n_cells={reg.sum()} c in [{C[ci.min()]},{C[ci.max()]}] s_w in [{S[sj.min()]},{S[sj.max()]}]  ; LL(w=0)={L0:.3f}; LL range {L.min():.2f}..{L.max():.2f}')
    # profile over c
    prof=L.max(1); print('   profile LL by c (every 0.25):',{float(C[k]):round(prof[k]-L.max(),2) for k in range(0,len(C),5)})
    profs=L.max(0); print('   profile LL by s_w (every 0.25):',{float(S[k]):round(profs[k]-L.max(),2) for k in range(4,len(S),5)})
    jc=np.argmin(np.abs(C+0.7)); print('   at c=-0.7: best s_w',S[L[jc].argmax()],'LL',round(L[jc].max()-L.max(),3))
    np.save(f'surface_{ver}.npy',L)
