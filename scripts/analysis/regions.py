import numpy as np, gc
D=np.load('mission_derived.npz'); t=D['t']
P=[np.load(f'part_{x}.npz') for x in ['lo_2009A_1','lo_2009B_1','lo_2010A','lo_2010B','2011_2019']]
tt=np.concatenate([p['t'] for p in P]); o=np.argsort(tt,kind='stable'); pos=np.concatenate([p['pos'] for p in P])[o].astype(float); del P; gc.collect()
Z=np.load('/mnt/user-data/uploads/omni5_2008_2019.npz'); om=Z['met']
def at(k,win=6):  # 30-min running nanmean then interpolate to block mid-times
    v=Z[k].astype(float); ok=np.isfinite(v); c=np.convolve(np.where(ok,v,0),np.ones(win),'same'); n=np.convolve(ok,np.ones(win),'same')
    s=np.where(n>0,c/np.maximum(n,1),np.nan); good=np.isfinite(s)
    return np.interp(t+461,om[good],s[good])
Pd,Bz,bsx,bsy,bsz=at('P'),at('Bz_gsm'),at('bsn_x'),at('bsn_y'),at('bsn_z')
# J2000 equatorial -> GSE-ish (X to Sun, Z ecliptic north)
eps=np.deg2rad(23.4392911)
def to_ecl(v): return np.stack([v[...,0],np.cos(eps)*v[...,1]+np.sin(eps)*v[...,2],-np.sin(eps)*v[...,1]+np.cos(eps)*v[...,2]],-1)
n=(2444244.5+(t-15)/86400)-2451545.0; L=np.deg2rad(280.460+0.9856474*n); g=np.deg2rad(357.528+0.9856003*n)
lam=L+np.deg2rad(1.915)*np.sin(g)+np.deg2rad(0.020)*np.sin(2*g)
pe=to_ecl(pos); X=pe[:,0]*np.cos(lam)+pe[:,1]*np.sin(lam); Y=-pe[:,0]*np.sin(lam)+pe[:,1]*np.cos(lam); Zg=pe[:,2]
# 4 deg aberration of the solar wind flow: rotate about Z
ab=np.deg2rad(4); Xa=X*np.cos(ab)-Y*np.sin(ab); Ya=X*np.sin(ab)+Y*np.cos(ab)
r=np.sqrt(Xa**2+Ya**2+Zg**2); th=np.arccos(np.clip(Xa/r,-1,1)); rho=np.hypot(Ya,Zg)
# Shue et al. 1998 magnetopause
r0=(10.22+1.29*np.tanh(0.184*(Bz+8.14)))*Pd**(-1/6.6); al=(0.58-0.007*Bz)*(1+0.024*np.log(Pd))
rmp=r0*(2/(1+np.cos(th)))**al
# Bow shock: Slavin & Holzer 1981 conic (focus x0=3, L=23.3, e=1.16), scaled to OMNI bow-shock-nose distance
rbsn=np.sqrt(bsx**2+bsy**2+bsz**2); s=rbsn/(3+23.3/2.16)
xf=Xa-3*s; rf=np.hypot(xf,rho); cf=xf/np.maximum(rf,1e-9); denom=1+1.16*cf
inside_bs=np.where(denom>0, rf<=s*23.3/np.maximum(denom,1e-9), True)
region=np.where(~np.isfinite(Pd)|~np.isfinite(rbsn),'unknown',np.where(r<rmp,'magnetosphere',np.where(inside_bs,'magnetosheath','solar wind')))
np.savez('regions.npz',region=region,X=X,Y=Y,Z=Zg,Pd=Pd,Bz=Bz,rmp=rmp,r=r)
import collections; c=collections.Counter(region); print({k:round(v/len(t),3) for k,v in c.items()})
cls=D['cls']; R=D['R']
for lab in ['solar wind','magnetosheath','magnetosphere','unknown']:
    m=region==lab
    print(f"{lab:13s} blocks {m.sum():6d}  P-event frac {np.mean(cls[m]=='P'):.3f}  N {np.mean(cls[m]=='N'):.3f}  A {np.mean(cls[m]=='A'):.3f}  median R {np.median(R[m]):.0f}")
