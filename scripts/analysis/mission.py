import numpy as np, collections, datetime as dt, gc
P=[np.load(f'part_{x}.npz') for x in ['lo_2009A_1','lo_2009B_1','lo_2010A','lo_2010B','2011_2019']]
t=np.concatenate([p['t'] for p in P]); orb=np.concatenate([p['orbit'] for p in P]); pos=np.concatenate([p['pos'] for p in P])
mon=np.concatenate([p['mon'] for p in P]).astype(np.float32); H=np.concatenate([p['H'] for p in P]); DE=np.concatenate([p['de'] for p in P])
del P; gc.collect()
o=np.argsort(t,kind='stable'); t,orb,pos,mon,H,DE=t[o],orb[o],pos[o],mon[o],H[o],DE[o]
BS=922.3; R=np.linalg.norm(pos,axis=1)
tot=mon.sum((2,3))/BS; gold=mon[:,:,0].sum(2)/BS; alltot=tot.sum(1); good=tot.min(1)>0
gf=np.where(good,gold.sum(1)/np.maximum(alltot,1e-9),np.nan)
base=np.zeros_like(tot); gfmed=np.zeros(len(t))
keys,inv=np.unique(orb,return_inverse=True)
for i,a in enumerate(keys):
    m=inv==i; base[m]=np.percentile(tot[m],25,axis=0); gfmed[m]=np.nanmedian(gf[m])
ar=alltot/base.sum(1); dgf=gf-gfmed
flag=good&(ar>1.5)&((tot/np.maximum(base,1e-3)>1.3).sum(1)>=5)
ev=[];i=0;n=len(t)
while i<n:
    if not flag[i]: i+=1; continue
    j=i
    while j+1<n and flag[j+1] and orb[j+1]==orb[i] and t[j+1]-t[j]<1.5*BS: j+=1
    if j>i:
        k=np.arange(i,j+1); w=np.maximum(alltot[k]-base[k].sum(1),0); d=np.nansum(w*dgf[k])/max(w.sum(),1e-9)
        ev.append((i,j,'P' if d>0.02 else ('N' if d<-0.01 else 'A'),R[k[np.argmax(ar[k])]]))
    i=j+1
evm=np.zeros(n,bool); cls_blk=np.full(n,'',dtype='U1')
for a,b,c,r in ev: evm[a:b+1]=True; cls_blk[a:b+1]=c
quiet=(~evm)&(ar<1.1)&good
U=np.array([dt.datetime(1980,1,6)+dt.timedelta(seconds=float(x)) for x in t[::1]]) if False else None
yr=(1980+ (t/86400+5)/365.2425).astype(int)  # approx year
yr=np.array([ (dt.datetime(1980,1,6)+dt.timedelta(seconds=float(x))).year for x in t])
np.savez('mission_derived.npz',t=t,orb=orb,R=R,tot=tot,base=base,good=good,gf=gf,gfmed=gfmed,ar=ar,quiet=quiet,evm=evm,cls=cls_blk,yr=yr)
np.save('mission_events.npy',np.array([(a,b,c,r) for a,b,c,r in ev],dtype=object),allow_pickle=True)
print("year arcs  hours  hrs_up(R>25)  P  N  A  P_up/100h_up  N/100h  quietMon  quietGF  quietH_gold  P_H_gold")
for y in range(2008,2020):
    m=yr==y
    if m.sum()==0: continue
    E=[e for e in ev if yr[e[0]]==y]; hrs=m.sum()*BS/3600; up=(m&(R>25)).sum()*BS/3600
    cnt=collections.Counter(e[2] for e in E); pu=sum(1 for e in E if e[2]=='P' and e[3]>25)
    q=m&quiet; Hq=DE[q][:,:,0,:].sum((0,1)); qg=Hq[0]/max(Hq.sum(),1)
    pm=m&(cls_blk=='P'); Hp=DE[pm][:,:,0,:].sum((0,1)); pg=Hp[0]/max(Hp.sum(),1)
    print(f"{y} {len(np.unique(orb[m])):4d} {hrs:6.0f} {up:6.0f}   {cnt['P']:4d} {cnt['N']:4d} {cnt['A']:4d}   {100*pu/max(up,1):6.2f}   {100*cnt['N']/max(hrs,1):6.2f}  {np.median(alltot[q]):7.0f}  {np.nanmedian(gf[q]):.3f}   {qg:.3f}   {pg:.3f}")
