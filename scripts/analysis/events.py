import numpy as np, datetime as dt
C=np.load('cube_2009.npz'); D=np.load('derived.npz')
t=C['t']; orb=C['orbit']; mon=C['mon']; H=C['H']; R=D['R']; tot=D['tot']; base=D['base']; good=D['good']; gf=D['gf']
BS=922.3
alltot=tot.sum(1); allbase=base.sum(1); aratio=alltot/allbase
gfmed=np.zeros(len(t))
for o in np.unique(orb):
    m=orb==o; gfmed[m]=np.nanmedian(gf[m])
dgf=gf-gfmed
breadth=(tot/np.maximum(base,1e-3)>1.3).sum(1)
flag=good&(aratio>1.5)&(breadth>=5)
cls=np.where(dgf>0.02,'P',np.where(dgf<-0.01,'N','A'))   # particle-like, noise-like, ambiguous
ev=[]; i=0; n=len(t)
while i<n:
    if not flag[i]: i+=1; continue
    j=i
    while j+1<n and flag[j+1] and orb[j+1]==orb[i] and t[j+1]-t[j]<1.5*BS: j+=1
    k=np.arange(i,j+1); p=k[np.argmax(aratio[k])]
    c=collections_c=None
    # class by excess-weighted dgf
    w=np.maximum(alltot[k]-allbase[k],0); d=np.nansum(w*dgf[k])/max(w.sum(),1e-9)
    c='P' if d>0.02 else ('N' if d<-0.01 else 'A')
    # direction: golden excess by sector, summed over ESAs
    gs=(mon[k][:,:,0,:]-np.median(mon[orb==orb[i]][:,:,0,:],0)).sum((0,1)).clip(0)
    ang=np.rad2deg(np.angle((gs*np.exp(1j*np.deg2rad(np.arange(6)*60+30))).sum()))%360
    conc=abs((gs*np.exp(1j*np.deg2rad(np.arange(6)*60+30))).sum())/max(gs.sum(),1e-9)
    # energy spectrum of excess (monitor total per ESA)
    spec=(tot[k]-base[k]).sum(0)*BS
    ev.append(dict(orbit=orb[i],t0=t[i],t1=t[j]+BS,nb=j-i+1,peak=aratio[p],dgf=d,cls=c,R=R[p],Rmin=R[k].min(),
                   ang=ang,conc=conc,spec=spec,i0=i,i1=j))
    i=j+1
np.save('events_2009.npy',ev,allow_pickle=True)
import collections
print("events",len(ev),collections.Counter(e['cls'] for e in ev))
for c in 'PNA':
    E=[e for e in ev if e['cls']==c]
    if not E: continue
    nb=np.array([e['nb'] for e in E]); Rr=np.array([e['R'] for e in E]); pk=np.array([e['peak'] for e in E])
    sp=np.array([e['spec']/max(e['spec'].sum(),1) for e in E]); 
    print(f"{c}: n={len(E)} dur_h med {np.median(nb)*BS/3600:.1f} p90 {np.percentile(nb,90)*BS/3600:.1f}  peak med {np.median(pk):.1f}  R med {np.median(Rr):.0f} [p10 {np.percentile(Rr,10):.0f}, p90 {np.percentile(Rr,90):.0f}]  conc med {np.median([e['conc'] for e in E]):.2f}")
    print("    mean excess spectrum by ESA (fraction):",np.round(sp.mean(0),3))
    U=[dt.datetime(1980,1,6)+dt.timedelta(seconds=float(e['t0'])) for e in E]
    print("    by month:",collections.Counter(u.month for u in U))
