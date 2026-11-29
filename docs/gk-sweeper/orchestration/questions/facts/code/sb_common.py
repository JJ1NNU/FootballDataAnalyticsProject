import numpy as np, pandas as pd
R='/home/user/FootballDataAnalyticsProject/data/derived/statsbomb/'
PY=3.66
def ang(x,y):
    a1=np.arctan2(y-PY,x); a2=np.arctan2(y+PY,x)
    # opening angle at (x,y) between posts (0,+-PY)
    v1=np.stack([-x,PY-y],-1); v2=np.stack([-x,-PY-y],-1)
    c=(v1*v2).sum(-1)/np.linalg.norm(v1,axis=-1)/np.linalg.norm(v2,axis=-1)
    return np.arccos(np.clip(c,-1,1))
def in_tri(px,py,sx,sy):
    # triangle (sx,sy),(0,PY),(0,-PY); inclusive
    def cr(ax,ay,bx,by,cx,cy): return (bx-ax)*(cy-ay)-(by-ay)*(cx-ax)
    d1=cr(sx,sy,0,PY,px,py); d2=cr(0,PY,0,-PY,px,py); d3=cr(0,-PY,sx,sy,px,py)
    neg=(d1<0)|(d2<0)|(d3<0); pos=(d1>0)|(d2>0)|(d3>0)
    return ~(neg&pos)
def load():
    s=pd.read_csv(R+'shots.csv'); m=pd.read_csv(R+'matches.csv')
    s=s.merge(m[['match_id','gender']],on='match_id',how='left')
    f=s[(s.gender=='male')&(s.has_freeze==1)&(s.shot_type=='Open Play')&(s.body_part!='Head')&s.gk_x.notna()&s.gk_y.notna()].copy()
    f['X']=(120-f.x)*105/120; f['Y']=(f.y-40)*68/80
    f['GX']=(120-f.gk_x)*105/120; f['GY']=(f.gk_y-40)*68/80
    f['dist']=np.hypot(f.X,f.Y); f['ang']=ang(f.X.values,f.Y.values)
    f['gd']=np.hypot(f.GX,f.GY)
    f['tri']=in_tri(f.GX.values,f.GY.values,f.X.values,f.Y.values)
    f['set']=f.tri&(f.gd<=6); f['empty']=(~f.tri)&(f.gd>=10)
    f['M']=~(f['set']|f['empty'])
    return f
