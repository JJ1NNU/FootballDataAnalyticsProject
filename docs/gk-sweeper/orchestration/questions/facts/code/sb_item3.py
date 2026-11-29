import numpy as np, pandas as pd, pickle
from common import ang
m=pickle.load(open('xgset_models.pkl','rb'))['grid']
RHO=34.043584434741476
xs=np.r_[np.arange(1,104,2),104.5]; ys=np.arange(-33,34,2)
X,Y=np.meshgrid(xs,ys,indexing='ij'); X=X.ravel(); Y=Y.ravel(); R=np.hypot(X,Y)
out=R>RHO
print('cells',len(X),'outside rho',out.sum())
Xo,Yo,Ro=X[out],Y[out],R[out]
pa=m.predict_proba(np.c_[np.full(len(Xo),RHO),ang(Xo,Yo)])
qx,qy=RHO*Xo/Ro,RHO*Yo/Ro
pb=m.predict_proba(np.c_[np.full(len(Xo),RHO),ang(qx,qy)])
diff=pa-pb; rel=pb/pa
q=[0,.05,.25,.5,.75,.95,1]
print(pd.DataFrame({'xg_a':np.quantile(pa,q),'xg_b':np.quantile(pb,q),'a_minus_b':np.quantile(diff,q),'abs_diff':np.quantile(np.abs(diff),q),'b_over_a':np.quantile(rel,q)},index=q).to_string())
print('mean a',pa.mean(),'mean b',pb.mean(),'share b>=a',(pb>=a if False else (pb>=pa)).mean())
print('angle a deg range',np.degrees(ang(Xo,Yo)).min(),np.degrees(ang(Xo,Yo)).max(),'angle b deg range',np.degrees(ang(qx,qy)).min(),np.degrees(ang(qx,qy)).max())
# training support: angle range of xG_set shots with dist in [32,36]
from common import load
f=load(); d=f[f['set']]; z=d[(d.dist>32)&(d.dist<36)]
print('train shots 32-36m n',len(z),'angle deg q0,1,5,50,99,100',np.degrees(np.quantile(z.ang,[0,.01,.05,.5,.99,1])))
print('cells outside rho with angle_a below train min angle (32-36m):',(ang(Xo,Yo)<z.ang.min()).sum())
for x,y in [(40,1),(50,1),(40,25),(60,33),(36,33),(103,1),(104.5,33)]:
    xx,yy=float(x),float(y); r=np.hypot(xx,yy)
    a=m.predict_proba(np.array([[RHO,ang(np.array(xx),np.array(yy))]]))[0]
    b=m.predict_proba(np.array([[RHO,ang(np.array(RHO*xx/r),np.array(RHO*yy/r))]]))[0]
    print((x,y),round(r,1),round(a,5),round(b,5))
