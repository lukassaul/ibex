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

# --- line-of-sight geometry in GSE-like frame (X to Sun, Z ecliptic north) ---
out=[]
for x in rows:
    a=x['i0']; S=to_ecl(sun(t[a])); Zh=np.array([0,0,1.]); Xh=S-S@Zh*Zh; Xh/=np.linalg.norm(Xh); Yh=np.cross(Zh,Xh)
    M=np.stack([Xh,Yh,Zh])
    p=M@to_ecl(pos[a].astype(float))
    V=moon.radec_to_vec(RA[a].astype(float),DEC[a].astype(float)).reshape(6,10,3).mean(1); V/=np.linalg.norm(V,axis=1,keepdims=True)
    L=M@to_ecl(V[x['sector']])
    E=-pos[a]/np.linalg.norm(pos[a]); close=int(np.argmin(np.rad2deg(np.arccos(np.clip(V@E,-1,1)))))
    s=np.linspace(0,300,3001); P_=p[None,:]+s[:,None]*L[None,:]
    rho=np.hypot(P_[:,1],P_[:,2]); r=np.linalg.norm(P_,axis=1)
    k=np.argmin(r)                     # closest approach to Earth
    # where does the LOS pass through the tail cylinder (X<-10, rho<25)?
    tail=((P_[:,0]<-10)&(rho<25)).any()
    up=((P_[:,0]>12)&(P_[:,0]<40)&(rho<40)).any()      # foreshock / upstream of bow shock
    sheath=((r>10)&(r<25)&(P_[:,0]>-10)).any()          # dayside/flank magnetosheath shell
    out.append(dict(earth_sector=(close==x['sector']),pX=p[0],pY=p[1],pZ=p[2],ca_r=r[k],ca_X=P_[k,0],tail=tail,up=up,sheath=sheath,lat=x['lat'],dur=x['dur'],R=x['R'],t=t[a],i0=a,sector=x['sector']))
np.save('los.npy',out,allow_pickle=True)
import collections
for lab,sel in [("Earth-sector",True),("non-Earth",False)]:
    O=[o for o in out if o['earth_sector']==sel]
    g=lambda k: np.array([o[k] for o in O])
    print(f"\n{lab}: n={len(O)}")
    print("  IBEX X (sunward +): quartiles",np.round(np.percentile(g('pX'),[25,50,75]),0)," fraction IBEX on night side (X<0): %.2f"%(g('pX')<0).mean())
    print("  LOS closest approach to Earth (RE): quartiles",np.round(np.percentile(g('ca_r'),[25,50,75]),0))
    print("  LOS crosses tail (X<-10, rho<25): %.2f   upstream (12<X<40): %.2f   sheath shell: %.2f"%(g('tail').mean(),g('up').mean(),g('sheath').mean()))
    print("  |ecl lat|>45: %.2f ; median duration %.1f h"%((abs(g('lat'))>45).mean(),np.median(g('dur'))/3600))
