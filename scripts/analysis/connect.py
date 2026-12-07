import numpy as np, datetime as dt
D=np.load('mission_derived.npz'); RG=np.load('regions.npz'); t=D['t']; reg=RG['region']; cls=D['cls']; orb=D['orb']
Z=np.load('/mnt/user-data/uploads/omni5_2008_2019.npz'); om=Z['met']
def at(k):
    v=Z[k].astype(float); g=np.isfinite(v); return np.interp(t+461,om[g],v[g])
Bx,By,Bz=at('Bx'),at('By_gse'),at('Bz_gse'); bsn=np.sqrt(at('bsn_x')**2+at('bsn_y')**2+at('bsn_z')**2)
X,Y,Zg=RG['X'],RG['Y'],RG['Z']
ab=np.deg2rad(4)
def inside_bs(x,y,z,rb):
    xa=x*np.cos(ab)-y*np.sin(ab); ya=x*np.sin(ab)+y*np.cos(ab); rho=np.hypot(ya,z); s=rb/(3+23.3/2.16)
    xf=xa-3*s; rf=np.hypot(xf,rho); c=xf/np.maximum(rf,1e-9); d=1+1.16*c
    return np.where(d>0, rf<=s*23.3/np.maximum(d,1e-9), True)
sw=reg=='solar wind'
idx=np.where(sw)[0]
b=np.stack([Bx[idx],By[idx],Bz[idx]],1); b/=np.linalg.norm(b,axis=1,keepdims=True)
p=np.stack([X[idx],Y[idx],Zg[idx]],1)
conn=np.zeros(len(idx),bool); dist=np.full(len(idx),np.nan)
for sgn in (1,-1):
    for s in np.arange(1,301,1.0):
        q=p+sgn*s*b; hit=inside_bs(q[:,0],q[:,1],q[:,2],bsn[idx])&~conn
        dist[hit]=s; conn|=hit
cone=np.rad2deg(np.arccos(np.abs(Bx[idx])/np.sqrt(Bx[idx]**2+By[idx]**2+Bz[idx]**2)))
np.savez('connect.npz',idx=idx,conn=conn,dist=dist,cone=cone)
isP=cls[idx]=='P'; quiet=D['quiet'][idx]
print(f"solar-wind blocks: {len(idx)}; magnetically connected to bow shock (within 300 RE along B): {conn.mean():.2f}")
print(f"  in P events: connected {conn[isP].mean():.2f}  (n={isP.sum()})")
print(f"  quiet blocks: connected {conn[quiet].mean():.2f}")
print(f"  P-event probability: connected {isP[conn].mean():.3f}  vs unconnected {isP[~conn].mean():.3f}  (ratio {isP[conn].mean()/max(isP[~conn].mean(),1e-9):.1f}x)")
print(f"  IMF cone angle median: P events {np.median(cone[isP]):.0f} deg, quiet {np.median(cone[quiet]):.0f} deg")
for lo,hi in [(0,20),(20,40),(40,60),(60,90)]:
    m=(cone>=lo)&(cone<hi); print(f"    cone {lo}-{hi}: P prob {isP[m].mean():.3f} (n={m.sum()})")
# orbit 11 IMF around the event
m=(orb=='o0011'); T0=t[m][0]
sel=(om>T0+110*3600)&(om<T0+134*3600)
print("\norbit 11 hourly IMF (GSE) around the event (hours since orbit start):")
for h in range(112,134,1):
    s=(om>=T0+h*3600)&(om<T0+(h+1)*3600)
    bx,by,bz=[np.nanmean(Z[k][s]) for k in ('Bx','By_gse','Bz_gse')]
    print(f"  {h:4d}h  {dt.datetime(1980,1,6)+dt.timedelta(seconds=float(T0+h*3600)-15):%m-%d %H:%M}  Bx {bx:+5.1f} By {by:+5.1f} Bz {bz:+5.1f}  cone {np.rad2deg(np.arccos(abs(bx)/np.sqrt(bx*bx+by*by+bz*bz))):4.0f}")
