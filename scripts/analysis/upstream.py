import numpy as np, collections, datetime as dt, gc
D=np.load('mission_derived.npz'); RG=np.load('regions.npz'); t=D['t']; reg=RG['region']; cls=D['cls']; ar=D['ar']; orb=D['orb']; tot=D['tot']; base=D['base']
Z=np.load('/mnt/user-data/uploads/omni5_2008_2019.npz'); om=Z['met']
def at(k,tq):
    v=Z[k].astype(float); g=np.isfinite(v); return np.interp(tq,om[g],v[g])
X,Y,Zg=RG['X'],RG['Y'],RG['Z']; ab=np.deg2rad(4)
bsn=np.sqrt(at('bsn_x',t+461)**2+at('bsn_y',t+461)**2+at('bsn_z',t+461)**2)
xa=X*np.cos(ab)-Y*np.sin(ab); ya=X*np.sin(ab)+Y*np.cos(ab); rho=np.hypot(ya,Zg); s=bsn/(3+23.3/2.16)
xf=xa-3*s; rf=np.hypot(xf,rho); c=xf/rf; d=1+1.16*c; margin=rf-np.where(d>0,s*23.3/np.maximum(d,1e-9),np.inf)
ev=np.load('mission_events.npy',allow_pickle=True)
far=[];sheath=[]
for a,b,cl,r in ev:
    if cl!='P': continue
    k=np.arange(a,b+1)
    if np.mean(reg[k]=='solar wind')>=0.8 and margin[k].min()>10: far.append((a,b))
    elif np.mean(reg[k]=='magnetosheath')>=0.8: sheath.append((a,b))
print("far-upstream P events:",len(far),"; sheath P events:",len(sheath))
# control: random quiet far-upstream SW blocks
q=D['quiet']&(reg=='solar wind')&(margin>10); rng=np.random.default_rng(1); ctrl=rng.choice(np.where(q)[0],3000,replace=False)
keys=['P','N','V','T','B','Bz_gsm','By_gse','Bx','AE','SYMH','MA','beta']
lags=np.arange(-12,12.01,0.25)*3600
def epoch(starts):
    out={}
    for k in keys:
        v=Z[k].astype(float); g=np.isfinite(v)
        M=np.array([np.interp(t[i]+lags,om[g],v[g]) for i in starts]); out[k]=M
    # IMF direction change rate: angle between consecutive 5-min vectors
    return out
st=[a for a,b in far]
E=epoch(st); C=epoch(ctrl)
# IMF rotation: angle change over 30 min
def rot(starts):
    bx,by,bz=[Z[k].astype(float) for k in ('Bx','By_gse','Bz_gse')]; g=np.isfinite(bx)&np.isfinite(by)&np.isfinite(bz)
    res=[]
    for i in starts:
        tq=t[i]+lags; v=np.stack([np.interp(tq,om[g],x[g]) for x in (bx,by,bz)],1); v/=np.linalg.norm(v,axis=1,keepdims=True)
        w=np.stack([np.interp(tq+1800,om[g],x[g]) for x in (bx,by,bz)],1); w/=np.linalg.norm(w,axis=1,keepdims=True)
        res.append(np.rad2deg(np.arccos(np.clip((v*w).sum(1),-1,1))))
    return np.array(res)
E['rot30']=rot(st); C['rot30']=rot(ctrl)
np.savez('upstream_epoch.npz',lags=lags,**{'E_'+k:v for k,v in E.items()},**{'C_'+k:v for k,v in C.items()})
z0=np.argmin(abs(lags))
print("\nmedian at onset (events vs control), and change from -6h to onset (events):")
for k in keys+['rot30']:
    e=np.nanmedian(E[k],0); cc=np.nanmedian(C[k],0)
    print(f"  {k:7s} onset {e[z0]:8.2f} vs ctrl {cc[z0]:8.2f}   ev(-6h) {e[z0-24]:8.2f} -> ev(0) {e[z0]:8.2f} -> ev(+3h) {e[z0+12]:8.2f}")
# characteristics comparison far vs sheath
H=None
def summ(evs,lab):
    dur=[(b-a+1)*922.3/3600 for a,b in evs]; pk=[ar[a:b+1].max() for a,b in evs]
    sp=np.array([(tot[a:b+1]-base[a:b+1]).sum(0) for a,b in evs]).sum(0); sp/=sp.sum()
    print(f"  {lab}: n={len(evs)} dur med {np.median(dur):.1f} h p90 {np.percentile(dur,90):.1f}; peak med {np.median(pk):.2f}; monitor excess spectrum {np.round(sp,3)}")
print(); summ(far,'far upstream'); summ(sheath,'magnetosheath')
np.save('far_events.npy',np.array(far)); np.save('sheath_events.npy',np.array(sheath))
yrs=collections.Counter((dt.datetime(1980,1,6)+dt.timedelta(seconds=float(t[a]))).year for a,b in far); print(" far by year",dict(sorted(yrs.items())))
mon=collections.Counter((dt.datetime(1980,1,6)+dt.timedelta(seconds=float(t[a]))).month for a,b in far); print(" far by month",dict(sorted(mon.items())))
