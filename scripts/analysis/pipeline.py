import numpy as np, sys, collections
FILES=sys.argv[1:]; BS=922.3
T,ORB,MON,HH,OO,POS=[],[],[],[],[],[]
DE={k:[] for k in ['met','esa','species','tof_flag','phase','ra','dec']}
for f in FILES:
    z=np.load(f); t=z['blk_t']; o=z['blk_orbit']; e=z['blk_esa']
    for orb in sorted(set(o)):
        idx=[np.where((o==orb)&(e==k))[0] for k in range(1,9)]; n=min(len(i) for i in idx)
        if n<5: continue
        T.append(t[idx[0][:n]]); ORB+=[orb]*n; POS.append(z['blk_pos'][idx[0][:n]])
        MON.append(np.stack([z['blk_mon'][i[:n]] for i in idx],1).astype(np.float32))
        HH.append(np.stack([z['blk_H'][i[:n]] for i in idx],1).astype(np.float32))
        OO.append(np.stack([z['blk_O'][i[:n]] for i in idx],1).astype(np.float32))
    for k in DE: DE[k].append(z['de_'+k])
C=dict(t=np.concatenate(T),orbit=np.array(ORB),mon=np.concatenate(MON),H=np.concatenate(HH),O=np.concatenate(OO),pos=np.concatenate(POS))
np.savez('cube.npz',**C)
DE={k:np.concatenate(v) for k,v in DE.items()}; o=np.argsort(DE['met']); DE={k:v[o] for k,v in DE.items()}; np.savez('de.npz',**DE)
t,orb,mon=C['t'],C['orbit'],C['mon']; R=np.linalg.norm(C['pos'],axis=1)
tot=mon.sum((2,3))/BS; gold=mon[:,:,0].sum(2)/BS
base=np.zeros_like(tot); gfmed=np.zeros(len(t))
alltot=tot.sum(1); good=tot.min(1)>0; gf=np.where(good,gold.sum(1)/np.maximum(alltot,1e-9),np.nan)
for ob in np.unique(orb):
    m=orb==ob; base[m]=np.percentile(tot[m],25,axis=0); gfmed[m]=np.nanmedian(gf[m])
np.savez('derived.npz',tot=tot,base=base,good=good,gf=gf,gfmed=gfmed,R=R)
print("blocks",len(t),"orbits",len(np.unique(orb)),"DEs",len(DE['met']))
