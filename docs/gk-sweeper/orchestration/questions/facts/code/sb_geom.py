import numpy as np
from common import in_tri, PY
RA=6.0
def seg_dist(px,py,ax,ay,bx,by):
    vx,vy=bx-ax,by-ay; L=vx*vx+vy*vy
    t=np.where(L>0,((px-ax)*vx+(py-ay)*vy)/np.where(L>0,L,1),0); t=np.clip(t,0,1)
    return np.hypot(px-(ax+t*vx),py-(ay+t*vy))
def clip_pt(rx,ry,qy):
    # point where edge post(0,qy)->r leaves disk radius RA (if |r|>RA) else r
    dx,dy=rx,ry-qy; a=dx*dx+dy*dy; b=2*(qy*dy); c=qy*qy-RA*RA
    t=(-b+np.sqrt(np.maximum(b*b-4*a*c,0)))/(2*a)
    out=np.hypot(rx,ry)>RA; t=np.where(out,np.minimum(t,1),1)
    return t*dx, qy+t*dy
def dist_A(gx,gy,rx,ry):
    """Distance from g to A(r)=triangle(r,posts) ∩ disk(0,6). Vectorised."""
    gx,gy,rx,ry=np.broadcast_arrays(*map(np.asarray,(gx,gy,rx,ry)))
    gx,gy,rx,ry=[a.astype(float) for a in (gx,gy,rx,ry)]
    inside=in_tri(gx,gy,rx,ry)&(np.hypot(gx,gy)<=RA)
    ux,uy=clip_pt(rx,ry,PY); lx,ly=clip_pt(rx,ry,-PY)
    d=np.minimum.reduce([seg_dist(gx,gy,0,PY,ux,uy),seg_dist(gx,gy,0,-PY,lx,ly),seg_dist(gx,gy,0,-PY,0,PY)])
    ng=np.hypot(gx,gy); qx=RA*gx/np.where(ng>0,ng,1); qy=RA*gy/np.where(ng>0,ng,1)
    arc_ok=(np.hypot(rx,ry)>RA)&(ng>0)&in_tri(qx,qy,rx,ry)
    d=np.where(arc_ok,np.minimum(d,np.abs(ng-RA)),d)
    return np.where(inside,0.0,d)
