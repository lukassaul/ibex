import numpy as np, gc, sys
sys.path.insert(0,'/home/claude/ibex/scripts'); import moon
D=np.load('mission_derived.npz'); t=D['t']; orb=D['orb']; cls=D['cls']; quiet=D['quiet']
RG=np.load('regions.npz'); reg=RG['region']
far=np.load('far_events.npy'); inev=np.zeros(len(t),bool)
for a,b in far: inev[a:b+1]=True
# far-upstream blocks (same margin calc)
Z=np.load('/mnt/user-data/uploads/omni5_2008_2019.npz'); om=Z['met']
def at(k,tq): v=Z[k].astype(float); gg=np.isfinite(v); return np.interp(tq,om[gg],v[gg])
X,Y,Zg=RG['X'],RG['Y'],RG['Z']; ab=np.deg2rad(4)
bsn=np.sqrt(at('bsn_x',t+461)**2+at('bsn_y',t+461)**2+at('bsn_z',t+461)**2)
xa=X*np.cos(ab)-Y*np.sin(ab); ya=X*np.sin(ab)+Y*np.cos(ab); rho=np.hypot(ya,Zg); s=bsn/(3+23.3/2.16)
xf=xa-3*s; rf=np.hypot(xf,rho); c=xf/rf; d=1+1.16*c; margin=rf-np.where(d>0,s*23.3/np.maximum(d,1e-9),np.inf)
use=(reg=='solar wind')&(margin>10)&((cls=='')|inev)
idx=np.where(use)[0]; print("far-upstream blocks:",len(idx),"in events:",inev[idx].sum())
pos={(orb[i],int(round(t[i]))):j for j,i in enumerate(idx)}
V6=np.full((len(idx),6,3),np.nan)
def fill(oo,ttt,ra,dec):
    js=[];rows=[]
    for n_,(a,b) in enumerate(zip(oo,np.round(ttt).astype(np.int64))):
        j=pos.get((a,int(b)))
        if j is not None: js.append(j); rows.append(n_)
    if not js: return
    v=moon.radec_to_vec(ra[rows].astype(float),dec[rows].astype(float)).reshape(len(rows),6,10,3).mean(2)
    V6[js]=v/np.linalg.norm(v,axis=-1,keepdims=True)
for f in ['lo_2009A_1','lo_2009B_1','lo_2010A','lo_2010B']:
    z=np.load(f'/mnt/user-data/uploads/{f}.npz'); m=z['blk_esa']==1; fill(z['blk_orbit'][m],z['blk_t'][m],z['blk_ra'][m],z['blk_dec'][m])
z=np.load('/mnt/user-data/uploads/lo_lite_2011_2019.npz'); fill(z['e1_orbit'],z['e1_t'],z['e1_ra'],z['e1_dec'])
ok=np.isfinite(V6[:,0,0]); print("with directions:",ok.mean())
eps=np.deg2rad(23.4392911)
tm=t[idx]+461
n=(2444244.5+(tm-15)/86400)-2451545.0; L=np.deg2rad(280.460+0.9856474*n); gg=np.deg2rad(357.528+0.9856003*n)
lam=L+np.deg2rad(1.915)*np.sin(gg)+np.deg2rad(0.020)*np.sin(2*gg)
def gse(v):
    e=np.stack([v[...,0],np.cos(eps)*v[...,1]+np.sin(eps)*v[...,2],-np.sin(eps)*v[...,1]+np.cos(eps)*v[...,2]],-1)
    ll=lam.reshape((-1,)+(1,)*(v.ndim-2))
    return np.stack([e[...,0]*np.cos(ll)+e[...,1]*np.sin(ll),-e[...,0]*np.sin(ll)+e[...,1]*np.cos(ll),e[...,2]],-1)
G=gse(V6)                                     # sector look directions, GSE [m,6,3]
ax=np.cross(G[:,0],G[:,2]); ax/=np.linalg.norm(ax,axis=1,keepdims=True)   # normal to scan circle
ax*=np.sign(ax[:,0])[:,None]                  # sunward (+X)
Vf=np.stack([at('Vx',tm),at('Vy',tm),at('Vz',tm)],1)   # flow velocity, GSE (anti-sunward)
src=-Vf/np.linalg.norm(Vf,axis=1,keepdims=True)        # direction the wind comes FROM
alpha=np.rad2deg(np.arccos(np.clip((src*ax).sum(1),-1,1)))   # tilt of flow from spin axis
perp=src-(src*ax).sum(1,keepdims=True)*ax; perp/=np.linalg.norm(perp,axis=1,keepdims=True)
dots=np.einsum('msk,mk->ms',G,perp); flow_sec=np.argmax(dots,1)       # sector the off-axis flow component points to
# event peak sector
P=[np.load(f'part_{x}.npz') for x in ['lo_2009A_1','lo_2009B_1','lo_2010A','lo_2010B','2011_2019']]
tt=np.concatenate([p['t'] for p in P]); o=np.argsort(tt,kind='stable')
gold=np.concatenate([p['mon'][:,:,0,:].sum(1) for p in P])[o].astype(np.float32); del P; gc.collect()
keys,inv=np.unique(orb,return_inverse=True); gm=np.zeros_like(gold)
for i in range(len(keys)): m=inv==i; gm[m]=np.median(gold[m],0)
ex=(gold[idx]-gm[idx]).clip(0); pk=np.argmax(ex,1)
ev=inev[idx]&ok&(ex.sum(1)>0)
rel=(pk-flow_sec)%6
print("\nEvent blocks: peak sector relative to the sector of the flow's off-axis component (0 = same, 3 = opposite):")
print("  counts",np.bincount(rel[ev],minlength=6),"  (uniform would be ~%d each)"%(ev.sum()/6))
print("  same sector: %.2f   same or adjacent: %.2f   (chance 0.17 / 0.50)"%(np.mean(rel[ev]==0),np.mean(np.isin(rel[ev],[0,1,5]))))
print("\nTilt of solar-wind flow from spin axis, alpha (deg): events median %.1f, all far-upstream %.1f"%(np.median(alpha[ev]),np.median(alpha[ok])))
flux=at('N',tm)*np.linalg.norm(Vf,axis=1)*1e5/1e8
for flo,fhi in [(0,2),(2,4),(4,100)]:
    print(f"  flux {flo}-{fhi} e8:")
    for lo,hi in [(0,3),(3,5),(5,7),(7,10),(10,30)]:
        m=ok&(alpha>=lo)&(alpha<hi)&(flux>=flo)&(flux<fhi)
        if m.sum()>200: print(f"     alpha {lo:2d}-{hi:<2d}: event prob {inev[idx][m].mean():.4f} (n={m.sum()})")
# fixed in inertial/spin-phase frame? peak sector distribution
print("\nPeak sector (spin angle from SEP) distribution in event blocks:",np.bincount(pk[ev],minlength=6))
np.savez('scframe.npz',idx=idx,alpha=alpha,flow_sec=flow_sec,pk=pk,ev=ev,ok=ok)
