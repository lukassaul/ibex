import numpy as np, gc, sys
sys.path.insert(0,'/home/claude/ibex/scripts'); import moon
D=np.load('mission_derived.npz'); t=D['t']; orb=D['orb']; reg=np.load('regions.npz')['region']
far=np.load('far_events.npy'); sheath=np.load('sheath_events.npy')
P=[np.load(f'part_{x}.npz') for x in ['lo_2009A_1','lo_2009B_1','lo_2010A','lo_2010B','2011_2019']]
tt=np.concatenate([p['t'] for p in P]); o=np.argsort(tt,kind='stable')
g=np.concatenate([p['mon'][:,:,0,:].sum(1) for p in P])[o].astype(np.float32); del P; gc.collect()
keys,inv=np.unique(orb,return_inverse=True); gm=np.zeros_like(g)
for i in range(len(keys)): m=inv==i; gm[m]=np.median(g[m],0)
need=set()
for a,b in np.concatenate([far,sheath]): need.update(range(a,b+1))
need=np.array(sorted(need)); key={(orb[i],int(round(t[i]))):i for i in need}
V6={}
def fill(oo,ttt,ra,dec):
    for a,b,r,d in zip(oo,np.round(ttt).astype(np.int64),ra,dec):
        i=key.get((a,int(b)))
        if i is not None:
            v=moon.radec_to_vec(r.astype(float),d.astype(float)).reshape(6,10,3).mean(1); V6[i]=v/np.linalg.norm(v,axis=1,keepdims=True)
for f in ['lo_2009A_1','lo_2009B_1','lo_2010A','lo_2010B']:
    z=np.load(f'/mnt/user-data/uploads/{f}.npz'); m=z['blk_esa']==1; fill(z['blk_orbit'][m],z['blk_t'][m],z['blk_ra'][m],z['blk_dec'][m])
z=np.load('/mnt/user-data/uploads/lo_lite_2011_2019.npz'); fill(z['e1_orbit'],z['e1_t'],z['e1_ra'],z['e1_dec'])
Z=np.load('/mnt/user-data/uploads/omni5_2008_2019.npz'); om=Z['met']
def at(k,tq): v=Z[k].astype(float); gg=np.isfinite(v); return np.interp(tq,om[gg],v[gg])
eps=np.deg2rad(23.4392911)
def gse(v,met):
    e=np.stack([v[...,0],np.cos(eps)*v[...,1]+np.sin(eps)*v[...,2],-np.sin(eps)*v[...,1]+np.cos(eps)*v[...,2]],-1)
    n=(2444244.5+(met-15)/86400)-2451545.0; L=np.deg2rad(280.460+0.9856474*n); gg=np.deg2rad(357.528+0.9856003*n)
    lam=L+np.deg2rad(1.915)*np.sin(gg)+np.deg2rad(0.020)*np.sin(2*gg)
    return np.stack([e[...,0]*np.cos(lam)+e[...,1]*np.sin(lam),-e[...,0]*np.sin(lam)+e[...,1]*np.cos(lam),e[...,2]],-1)
def analyse(evs,lab,blockwise=True):
    pk_ang=[];oth=[];best=0;nn=0
    for a,b in evs:
        for i in range(a,b+1):
            if i not in V6: continue
            ex=(g[i]-gm[i]).clip(0)
            if ex.sum()<=0: continue
            B=np.array([at(k,t[i]+461) for k in ('Bx','By_gse','Bz_gse')]); B/=np.linalg.norm(B)
            L=gse(V6[i],t[i]+461); ang=np.rad2deg(np.arccos(np.abs(L@B)))   # 0 = along B, 90 = perpendicular
            s=int(np.argmax(ex)); pk_ang.append(ang[s]); oth+=list(np.delete(ang,s))
            best+= (s==int(np.argmax(ang))); nn+=1
    pk_ang=np.array(pk_ang); oth=np.array(oth)
    print(f"{lab}: blocks {nn}")
    print(f"  angle between peak-sector look direction and IMF: median {np.median(pk_ang):.0f} deg; frac >70 deg {np.mean(pk_ang>70):.2f}")
    print(f"  same for the other 5 sectors:                    median {np.median(oth):.0f} deg; frac >70 deg {np.mean(oth>70):.2f}")
    print(f"  peak sector is the MOST perpendicular-to-B sector in {best/nn:.2f} of blocks (chance ~0.17)")
analyse(far,'far-upstream events'); analyse(sheath,'magnetosheath events (IMF upstream, B in sheath differs)')
