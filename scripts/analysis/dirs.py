import numpy as np, datetime as dt, gc, sys
sys.path.insert(0,'/home/claude/ibex/scripts'); import moon
D=np.load('mission_derived.npz'); ev=np.load('mission_events.npy',allow_pickle=True)
t,orb,R=D['t'],D['orb'],D['R']
# monitors (golden by sector, summed over ESA) and pos
P=[np.load(f'part_{x}.npz') for x in ['lo_2009A_1','lo_2009B_1','lo_2010A','lo_2010B','2011_2019']]
tt=np.concatenate([p['t'] for p in P]); o=np.argsort(tt,kind='stable')
g=np.concatenate([p['mon'][:,:,0,:].sum(1) for p in P])[o].astype(float)   # [n,6]
pos=np.concatenate([p['pos'] for p in P])[o]; del P; gc.collect()
assert np.allclose(tt[o],t)
# RA/Dec of 60 bins per block (ESA1)
RA=np.full((len(t),60),np.nan,np.float32); DEC=RA.copy()
key={}
for i,(a,b) in enumerate(zip(orb,np.round(t).astype(np.int64))): key[(a,b)]=i
def fill(oo,ttt,ra,dec):
    for a,b,r,d in zip(oo,np.round(ttt).astype(np.int64),ra,dec):
        i=key.get((a,b))
        if i is not None: RA[i]=r; DEC[i]=d
for f in ['lo_2009A_1','lo_2009B_1','lo_2010A','lo_2010B']:
    z=np.load(f'/mnt/user-data/uploads/{f}.npz'); m=z['blk_esa']==1; fill(z['blk_orbit'][m],z['blk_t'][m],z['blk_ra'][m],z['blk_dec'][m])
z=np.load('/mnt/user-data/uploads/lo_lite_2011_2019.npz'); fill(z['e1_orbit'],z['e1_t'],z['e1_ra'].astype(np.float32),z['e1_dec'].astype(np.float32))
print("blocks with directions:",np.isfinite(RA[:,0]).mean())
# Sun direction (geocentric, low precision)
def sun(met):
    n=(2444244.5+(met-15)/86400)-2451545.0; L=np.deg2rad(280.460+0.9856474*n); gm=np.deg2rad(357.528+0.9856003*n)
    lam=L+np.deg2rad(1.915)*np.sin(gm)+np.deg2rad(0.020)*np.sin(2*gm); eps=np.deg2rad(23.439)
    return np.stack([np.cos(lam),np.cos(eps)*np.sin(lam),np.sin(eps)*np.sin(lam)],-1)
eps=np.deg2rad(23.4392911)
def to_ecl(v): return np.stack([v[...,0],np.cos(eps)*v[...,1]+np.sin(eps)*v[...,2],-np.sin(eps)*v[...,1]+np.cos(eps)*v[...,2]],-1)
qmed={}
keys,inv=np.unique(orb,return_inverse=True)
gmed=np.zeros_like(g)
for i in range(len(keys)): m=inv==i; gmed[m]=np.median(g[m],0)
rows=[]
for a,b,c,r in ev:
    if c!='P' or r<=25: continue
    k=np.arange(a,b+1); exc=(g[k]-gmed[k]).clip(0).sum(0)
    if exc.sum()<=0 or not np.isfinite(RA[a,0]): continue
    s=int(np.argmax(exc)); frac=exc[s]/exc.sum()
    bins=np.arange(10*s,10*s+10); L=moon.radec_to_vec(RA[a,bins].astype(float),DEC[a,bins].astype(float)).mean(0); L/=np.linalg.norm(L)
    S=sun(t[a]); E=-pos[a]/np.linalg.norm(pos[a]); Le=to_ecl(L); Se=to_ecl(S)
    lon=np.rad2deg(np.arctan2(Le[1],Le[0]))%360; lat=np.rad2deg(np.arcsin(Le[2])); slon=np.rad2deg(np.arctan2(Se[1],Se[0]))%360
    mv=moon.moon_eq(t[a])-pos[a]; mang=np.rad2deg(np.arccos(np.clip(L@(mv/np.linalg.norm(mv)),-1,1)))
    rows.append(dict(i0=a,i1=b,t=t[a],dur=(b-a+1)*922.3,sector=s,frac=frac,lon=lon,lat=lat,dlon=(lon-slon+180)%360-180,
        sun_ang=np.rad2deg(np.arccos(np.clip(L@S,-1,1))),earth_ang=np.rad2deg(np.arccos(np.clip(L@E,-1,1))),moon_ang=mang,R=r,
        ibex_dlon=((np.rad2deg(np.arctan2(to_ecl(pos[a])[1],to_ecl(pos[a])[0]))-slon+180)%360-180)))
np.save('pdirs.npy',rows,allow_pickle=True); print("P upstream events with direction:",len(rows))

# --- is the peak sector the one pointing closest to Earth? ---
hit=0; tot=0; dE=[]
for x in rows:
    a=x['i0']; E=-pos[a]/np.linalg.norm(pos[a])
    V=moon.radec_to_vec(RA[a].astype(float),DEC[a].astype(float)).reshape(6,10,3).mean(1); V/=np.linalg.norm(V,axis=1,keepdims=True)
    ang=np.rad2deg(np.arccos(np.clip(V@E,-1,1))); close=int(np.argmin(ang))
    hit+= (close==x['sector']); tot+=1; dE.append(ang[x['sector']]-ang.min())
dE=np.array(dE)
print(f"peak sector == sector closest to Earth: {hit}/{tot} = {hit/tot:.2f} (chance 1/6 = 0.17)")
print("extra angle of peak sector beyond closest-to-Earth sector: hist",np.histogram(dE,bins=[0,1,60,120,180])[0])
