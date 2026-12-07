import numpy as np, sys, collections
sys.path.insert(0,'/home/claude/ibex/scripts'); import moon
Zs=[np.load(f'/mnt/user-data/uploads/{f}.npz') for f in ['0b0616d7-hi_2009A','d84c78eb-hi_2009B']]
T,ORB,G,Q,POS,RA,DEC=[],[],[],[],[],[],[]
for z in Zs:
    o,e,t=z['blk_orbit'],z['blk_esa'],z['blk_t']
    e1={(a,int(round(b))):i for i,(a,b) in enumerate(zip(z['e1_orbit'],z['e1_t']))}
    for arc in sorted(set(o)):
        idx=[np.where((o==arc)&(e==k))[0] for k in range(1,7)]; idx=[i[np.argsort(t[i])] for i in idx]; n=min(len(i) for i in idx)
        if n<10: continue
        tt=t[idx[0][:n]]; T.append(tt); ORB+=[arc]*n; POS.append(z['blk_pos'][idx[0][:n]])
        G.append(np.stack([z['blk_groups'][i[:n]] for i in idx],1).astype(np.float32)); Q.append(np.stack([z['blk_QABC'][i[:n]] for i in idx],1).astype(np.float32))
        j=[e1.get((arc,int(round(x))),-1) for x in tt]; j=np.array(j)
        RA.append(np.where(j[:,None]>=0,z['e1_ra'][np.clip(j,0,None)].astype(float),np.nan)); DEC.append(np.where(j[:,None]>=0,z['e1_dec'][np.clip(j,0,None)].astype(float),np.nan))
t=np.concatenate(T); orb=np.array(ORB); G=np.concatenate(G); Qb=np.concatenate(Q); pos=np.concatenate(POS).astype(float); RA=np.concatenate(RA); DEC=np.concatenate(DEC)
BS=np.median(np.diff(t[orb==orb[0]])); print("Hi blocks",len(t),"block s",round(BS,1))
L=G[:,:,4:8,:]                      # long-window groups = all coincidences [n,6,4,6]
tot=L.sum((2,3))/BS; qabc=G[:,:,0,:].sum(2)/BS; good=tot.min(1)>0
alltot=tot.sum(1); qf=np.where(good,qabc.sum(1)/np.maximum(alltot,1e-9),np.nan)
base=np.zeros_like(tot); qmed=np.zeros(len(t))
keys,inv=np.unique(orb,return_inverse=True)
for i in range(len(keys)): m=inv==i; base[m]=np.percentile(tot[m],25,0); qmed[m]=np.nanmedian(qf[m])
ar=alltot/base.sum(1); dq=qf-qmed
flag=good&(ar>1.5)&((tot/np.maximum(base,1e-3)>1.3).sum(1)>=4)
ev=[];i=0;n=len(t)
while i<n:
    if not flag[i]: i+=1; continue
    j=i
    while j+1<n and flag[j+1] and orb[j+1]==orb[i] and t[j+1]-t[j]<1.5*BS: j+=1
    if j>i:
        k=np.arange(i,j+1); w=np.maximum(alltot[k]-base[k].sum(1),0); d=np.nansum(w*dq[k])/max(w.sum(),1e-9)
        ev.append((i,j,'P' if d>0.02 else ('N' if d<-0.01 else 'A')))
    i=j+1
cls=np.full(n,'',dtype='U1')
for a,b,c in ev: cls[a:b+1]=c
quiet=(cls=='')&(ar<1.1)&good
print("Hi events:",collections.Counter(c for _,_,c in ev))
# --- region classification (same models as Lo) ---
Z=np.load('/mnt/user-data/uploads/omni5_2008_2019.npz'); om=Z['met']; tm=t+BS/2
def at(k): v=Z[k].astype(float); g=np.isfinite(v); return np.interp(tm,om[g],v[g])
eps=np.deg2rad(23.4392911)
nd=(2444244.5+(tm-15)/86400)-2451545.0; Lm=np.deg2rad(280.460+0.9856474*nd); gm_=np.deg2rad(357.528+0.9856003*nd)
lam=Lm+np.deg2rad(1.915)*np.sin(gm_)+np.deg2rad(0.020)*np.sin(2*gm_)
def ecl(v): return np.stack([v[...,0],np.cos(eps)*v[...,1]+np.sin(eps)*v[...,2],-np.sin(eps)*v[...,1]+np.cos(eps)*v[...,2]],-1)
def gse(v):
    e=ecl(v); ll=lam.reshape((-1,)+(1,)*(v.ndim-2))
    return np.stack([e[...,0]*np.cos(ll)+e[...,1]*np.sin(ll),-e[...,0]*np.sin(ll)+e[...,1]*np.cos(ll),e[...,2]],-1)
P_=gse(pos); X,Y,Zg=P_[:,0],P_[:,1],P_[:,2]; ab=np.deg2rad(4)
xa=X*np.cos(ab)-Y*np.sin(ab); ya=X*np.sin(ab)+Y*np.cos(ab); r=np.sqrt(xa**2+ya**2+Zg**2); th=np.arccos(np.clip(xa/r,-1,1)); rho=np.hypot(ya,Zg)
Pd=np.clip(at('P'),0.1,None); Bz=at('Bz_gsm')
r0=(10.22+1.29*np.tanh(0.184*(Bz+8.14)))*Pd**(-1/6.6); al=(0.58-0.007*Bz)*(1+0.024*np.log(Pd)); rmp=r0*(2/(1+np.cos(th)))**al
bsn=np.sqrt(at('bsn_x')**2+at('bsn_y')**2+at('bsn_z')**2); s=bsn/(3+23.3/2.16)
xf=xa-3*s; rf=np.hypot(xf,rho); cf=xf/rf; d=1+1.16*cf; rbs=np.where(d>0,s*23.3/np.maximum(d,1e-9),1e3); margin=rf-rbs
reg=np.where(r<rmp,'magnetosphere',np.where(margin<=0,'magnetosheath','solar wind'))
for lab in ['solar wind','magnetosheath','magnetosphere']:
    m=reg==lab; print(f"  {lab:13s} {m.mean():.2f} of time; P-event block share {np.mean(cls[m]=='P'):.3f}, N {np.mean(cls[m]=='N'):.3f}")
# --- flow tilt & sector ---
V=moon.radec_to_vec(np.nan_to_num(RA),np.nan_to_num(DEC)).reshape(n,6,10,3).mean(2); V/=np.linalg.norm(V,axis=-1,keepdims=True)
Gs=gse(V); ax=np.cross(Gs[:,0],Gs[:,2]); ax/=np.linalg.norm(ax,axis=1,keepdims=True); ax*=np.sign(ax[:,0])[:,None]
Vf=np.stack([at('Vx'),at('Vy'),at('Vz')],1); src=-Vf/np.linalg.norm(Vf,axis=1,keepdims=True)
alpha=np.rad2deg(np.arccos(np.clip((src*ax).sum(1),-1,1)))
perp=src-(src*ax).sum(1,keepdims=True)*ax; perp/=np.linalg.norm(perp,axis=1,keepdims=True)
fsec=np.argmax(np.einsum('nsk,nk->ns',Gs,perp),1)
flux=at('N')*np.linalg.norm(Vf,axis=1)*1e5/1e8
far=(reg=='solar wind')&(margin>10)&np.isfinite(RA[:,0])
evP=cls=='P'
print("\nFar-upstream Hi blocks:",far.sum(),"; in P events:",(far&evP).sum())
for flo,fhi in [(0,2),(2,4),(4,100)]:
    row=[]
    for lo,hi in [(0,3),(3,5),(5,7),(7,10),(10,30)]:
        m=far&(flux>=flo)&(flux<fhi)&(alpha>=lo)&(alpha<hi)&((cls=='')|evP)
        row.append(f"{evP[m].mean()*100:5.2f}%(n={m.sum()})" if m.sum()>150 else "   --   ")
    print(f"  flux {flo}-{fhi}: "+"  ".join(row))
gq=G[:,:,0,:].sum(1); gqm=np.zeros_like(gq)
for i in range(len(keys)): m=inv==i; gqm[m]=np.median(gq[m],0)
pk=np.argmax(gq-gqm,1); e_=far&evP&((gq-gqm).max(1)>0)
rel=(pk-fsec)%6; print("  peak sector rel. to flow-tilt sector (0 same .. 3 opposite):",np.bincount(rel[e_],minlength=6),f" same {np.mean(rel[e_]==0):.2f}, same/adjacent {np.mean(np.isin(rel[e_],[0,1,5])):.2f}")
np.savez('hi_derived.npz',t=t,orb=orb,cls=cls,quiet=quiet,reg=reg,margin=margin,alpha=alpha,flux=flux,fsec=fsec,RA=RA,DEC=DEC,ar=ar,Qb=Qb,BS=BS)
