import numpy as np, gc, sys
D=np.load('mission_derived.npz'); t,orb,quiet,good=D['t'],D['orb'],D['quiet'],D['good']
reg=np.load('regions.npz')['region']; p=np.load('fit.npz')['p']
P=[np.load(f'part_{x}.npz') for x in ['lo_2009A_1','lo_2009B_1','lo_2010A','lo_2010B','2011_2019']]
tt=np.concatenate([q['t'] for q in P]); o=np.argsort(tt,kind='stable')
H=np.concatenate([q['H'] for q in P])[o]; del P; gc.collect()            # [n,8,60] uint16
key={(a,int(round(b))):i for i,(a,b) in enumerate(zip(orb,t))}
RA=np.full((len(t),60),np.nan,np.float32); DEC=RA.copy()
def fill(oo,ttt,ra,dec):
    for a,b,r,d in zip(oo,np.round(ttt).astype(np.int64),ra,dec):
        i=key.get((a,int(b)))
        if i is not None: RA[i]=r; DEC[i]=d
for f in ['lo_2009A_1','lo_2009B_1','lo_2010A','lo_2010B']:
    z=np.load(f'/mnt/user-data/uploads/{f}.npz'); m=z['blk_esa']==1; fill(z['blk_orbit'][m],z['blk_t'][m],z['blk_ra'][m],z['blk_dec'][m])
z=np.load('/mnt/user-data/uploads/lo_lite_2011_2019.npz'); fill(z['e1_orbit'],z['e1_t'],z['e1_ra'],z['e1_dec'])
# ecliptic lon/lat of each bin
eps=np.deg2rad(23.4392911); ra=np.deg2rad(RA.astype(float)); de=np.deg2rad(DEC.astype(float))
x=np.cos(de)*np.cos(ra); y=np.cos(de)*np.sin(ra); zz=np.sin(de)
ye=np.cos(eps)*y+np.sin(eps)*zz; ze=-np.sin(eps)*y+np.cos(eps)*zz
lon=np.rad2deg(np.arctan2(ye,x))%360; lat=np.rad2deg(np.arcsin(np.clip(ze,-1,1)))
# ram/anti-ram: look direction vs Earth's orbital velocity (ecliptic lon = Sun lon - 90)
nd=(2444244.5+(t+461-15)/86400)-2451545.0; Ls=280.460+0.9856474*nd; g=np.deg2rad(357.528+0.9856003*nd)
slon=(Ls+1.915*np.sin(g)+0.020*np.sin(2*g))%360; vlon=np.deg2rad(slon-90)
ram=(np.cos(np.deg2rad(lat))*np.cos(np.deg2rad(lon)-vlon[:,None]))>0
sel=quiet&good&(reg=="solar wind")&(p<0.05)&np.isfinite(RA[:,0])&(D["yr"]<=2015)
print("blocks selected for maps: %d of %d (%.0f%%)"%(sel.sum(),len(t),100*sel.mean()))
il=np.clip((lon/6).astype(int),0,59); ib=np.clip(((lat+90)/6).astype(int),0,29)
EXP=922.3/8/60
# per-orbit normalisation: divide each orbit's swath by its own median rate (per step), so orbit-to-orbit
# isotropic background changes (the vertical stripes) cancel; a ribbon crossing survives.
C=np.zeros((2,8,30,60)); E=np.zeros((2,8,30,60))
for side in (0,1):
    m=sel[:,None]&((ram if side==0 else ~ram))
    for o in np.unique(orb[sel]):
        mo=m&(orb==o)[:,None]; bi,bj=np.nonzero(mo)
        if len(bi)<200: continue
        pix=ib[bi,bj]*60+il[bi,bj]
        e=np.bincount(pix,minlength=1800)*EXP
        for k in range(8):
            c=np.bincount(pix,H[bi,k,bj].astype(float),minlength=1800); ok=e>0
            nrm=max(c[ok].sum(),1)/e[ok].sum()          # orbit mean rate (robust enough at these counts)
            med=np.median(c[ok]/e[ok]) if np.median(c[ok])>=5 else nrm
            C[side,k]+=c.reshape(30,60); E[side,k]+=(e*med).reshape(30,60)
np.savez('/home/claude/work/lo_maps_0915_orbnorm.npz',C=C,E=E)
print('done')
