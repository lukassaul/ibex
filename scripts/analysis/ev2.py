import numpy as np, collections, datetime as dt
C=np.load('cube.npz'); D=np.load('derived.npz'); DE=np.load('de.npz'); BS=922.3
t,orb,mon,H,O=C['t'],C['orbit'],C['mon'],C['H'],C['O']; tot,base,good,gf,gfmed,R=[D[k] for k in ['tot','base','good','gf','gfmed','R']]
alltot=tot.sum(1); allbase=base.sum(1); ar=alltot/allbase; dgf=gf-gfmed
flag=good&(ar>1.5)&((tot/np.maximum(base,1e-3)>1.3).sum(1)>=5)
sec=np.exp(1j*np.deg2rad(np.arange(6)*60+30))
ev=[];i=0;n=len(t)
while i<n:
    if not flag[i]: i+=1; continue
    j=i
    while j+1<n and flag[j+1] and orb[j+1]==orb[i] and t[j+1]-t[j]<1.5*BS: j+=1
    if j>i:
        k=np.arange(i,j+1); w=np.maximum(alltot[k]-allbase[k],0); d=np.nansum(w*dgf[k])/max(w.sum(),1e-9)
        gs=(mon[k][:,:,0,:]-np.median(mon[orb==orb[i]][:,:,0,:],0)).sum((0,1)).clip(0); z=(gs*sec).sum()
        ev.append(dict(orbit=orb[i],i0=i,i1=j,t0=t[i],nb=j-i+1,peak=ar[k].max(),dgf=d,cls='P' if d>0.02 else ('N' if d<-0.01 else 'A'),
             R=R[k[np.argmax(ar[k])]],Rmin=R[k].min(),ang=np.rad2deg(np.angle(z))%360,conc=abs(z)/max(gs.sum(),1e-9),spec=(tot[k]-base[k]).sum(0)*BS))
    i=j+1
np.save('events.npy',ev,allow_pickle=True)
evm=np.zeros(n,bool)
for e in ev: evm[e['i0']:e['i1']+1]=True
quiet=(~evm)&(ar<1.1)&good
met,sp,fl=DE['met'],DE['species'],DE['tof_flag']
def sel(mask):
    idx=np.where(mask)[0]; lo=np.searchsorted(met,t[idx]); hi=np.searchsorted(met,t[idx]+BS)
    s=np.zeros(len(met),bool)
    for a,b in zip(lo,hi): s[a:b]=True
    return s
def mix(s): f=fl[s]; return (len(f),round((f==0).mean(),3),round((f==0xD).mean(),3)) if len(f) else (0,)
year=np.array([dt.datetime(1980,1,6)+dt.timedelta(seconds=float(x)) for x in [e['t0'] for e in ev]])
print("events",len(ev),collections.Counter(e['cls'] for e in ev))
qs=sel(quiet); print("quiet H mix",mix(qs&(sp==2)),"O mix",mix(qs&(sp==4)))
for c in 'PNA':
    E=[e for e in ev if e['cls']==c]; m=np.zeros(n,bool)
    for e in E: m[e['i0']:e['i1']+1]=True
    s=sel(m); hx=np.zeros(8); ox=np.zeros(8)
    for e in E:
        k=np.arange(e['i0'],e['i1']+1); oq=quiet&(orb==e['orbit'])
        if oq.sum()<5: continue
        hx+=H[k].sum((0,2))-H[oq].sum(2).mean(0)*len(k); ox+=O[k].sum((0,2))-O[oq].sum(2).mean(0)*len(k)
    yrs=collections.Counter(y.year for y,e in zip(year,ev) if e['cls']==c)
    print(f"{c}: n={len(E)} by year {dict(yrs)} R med {np.median([e['R'] for e in E]):.0f}; H mix {mix(s&(sp==2))}; O mix {mix(s&(sp==4))}")
    print("   H excess by ESA",np.round(hx).astype(int)); print("   O excess by ESA",np.round(ox).astype(int), " O/H total",round(ox.sum()/max(hx.sum(),1),3))
