import numpy as np, gc
from scipy.optimize import curve_fit
D=np.load('mission_derived.npz'); t,orb,quiet,good=D['t'],D['orb'],D['quiet'],D['good']
reg=np.load('regions.npz')['region']; p=np.load('fit.npz')['p']
P=[np.load(f'part_{x}.npz') for x in ['lo_2009A_1','lo_2009B_1','lo_2010A','lo_2010B','2011_2019']]
tt=np.concatenate([q['t'] for q in P]); o=np.argsort(tt,kind='stable')
H=np.concatenate([q['H'] for q in P])[o]; O=np.concatenate([q['O'] for q in P])[o]; del P; gc.collect()
key={(a,int(round(b))):i for i,(a,b) in enumerate(zip(orb,t))}
RA=np.full((len(t),60),np.nan,np.float32); DEC=RA.copy()
def fill(oo,ttt,ra,dec):
    for a,b,r,d in zip(oo,np.round(ttt).astype(np.int64),ra,dec):
        i=key.get((a,int(b)))
        if i is not None: RA[i]=r; DEC[i]=d
for f in ['lo_2009A_1','lo_2009B_1','lo_2010A','lo_2010B']:
    z=np.load(f'/mnt/user-data/uploads/{f}.npz'); m=z['blk_esa']==1; fill(z['blk_orbit'][m],z['blk_t'][m],z['blk_ra'][m],z['blk_dec'][m])
z=np.load('/mnt/user-data/uploads/lo_lite_2011_2019.npz'); fill(z['e1_orbit'],z['e1_t'],z['e1_ra'],z['e1_dec'])
eps=np.deg2rad(23.4392911); ra=np.deg2rad(RA.astype(float)); de=np.deg2rad(DEC.astype(float))
x=np.cos(de)*np.cos(ra); y=np.cos(de)*np.sin(ra); zz=np.sin(de)
lon=np.rad2deg(np.arctan2(np.cos(eps)*y+np.sin(eps)*zz,x))%360; lat=np.rad2deg(np.arcsin(np.clip(-np.sin(eps)*y+np.cos(eps)*zz,-1,1)))
nd=(2444244.5+(t+461-15)/86400)-2451545.0; Ls=280.460+0.9856474*nd; g=np.deg2rad(357.528+0.9856003*nd)
slon=(Ls+1.915*np.sin(g)+0.020*np.sin(2*g))%360; vlon=np.deg2rad(slon-90)
ram=(np.cos(np.deg2rad(lat))*np.cos(np.deg2rad(lon)-vlon[:,None]))>0
sel=quiet&good&(reg=='solar wind')&(p<0.05)&np.isfinite(RA[:,0])
# fine 2-deg grid over the ISN region for fitting (bins are 6 deg wide; finer grid samples centres from many orbits)
L0,L1,B0,B1,dg=180,290,-45,45,2.0
nl,nb=int((L1-L0)/dg),int((B1-B0)/dg)
EXP=922.3/8/60
win=sel[:,None]&ram&(lon>=L0)&(lon<L1)&(lat>=B0)&(lat<B1)
bi,bj=np.nonzero(win); il=((lon[bi,bj]-L0)/dg).astype(int); ib=((lat[bi,bj]-B0)/dg).astype(int)
E=np.zeros((nb,nl)); np.add.at(E,(ib,il),EXP)
CH=np.zeros((8,nb,nl)); CO=np.zeros((8,nb,nl))
for k in range(8): np.add.at(CH[k],(ib,il),H[bi,k,bj]); np.add.at(CO[k],(ib,il),O[bi,k,bj])
np.savez('isn_grid.npz',E=E,CH=CH,CO=CO,L0=L0,B0=B0,dg=dg)
lc=L0+dg*(np.arange(nl)+.5); bc=B0+dg*(np.arange(nb)+.5); LL,BB=np.meshgrid(lc,bc)
def g2(X,A,l0,b0,sl,sb,c):
    l,b=X; return A*np.exp(-0.5*(((l-l0)/sl)**2+((b-b0)/sb)**2))+c
def fit(Cm,lab):
    m=E>30; r=Cm[m]/E[m]; err=np.sqrt(np.maximum(Cm[m],1))/E[m]
    j=np.argmax(np.where(m,Cm/np.maximum(E,1e-9),0)); p0=[r.max(),LL.flat[j],BB.flat[j],10,10,np.median(r)]
    try:
        po,pc=curve_fit(g2,(LL[m],BB[m]),r,p0=p0,sigma=err,absolute_sigma=True,maxfev=20000)
        pe=np.sqrt(np.diag(pc)); chi=np.sum(((r-g2((LL[m],BB[m]),*po))/err)**2)/(m.sum()-6)
        print(f"  {lab}: peak {po[0]:.3f}/s  centre lon {po[1]:6.1f}±{pe[1]:.1f}  lat {po[2]:+5.1f}±{pe[2]:.1f}  width {abs(po[3]):4.1f} x {abs(po[4]):4.1f} deg  bg {po[5]:.4f}  peak/bg {po[0]/max(po[5],1e-9):6.1f}  chi2/dof {chi:.1f}")
        return po,pe
    except Exception as ex: print("  ",lab,"fit failed",ex)
print("H, ram, 2009-2019 quiet solar-wind times, 2-deg sampling of 6-deg bins:")
for k in range(4): fit(CH[k],f"step {k+1}")
print("O:")
for k in range(8): fit(CO[k],f"step {k+1}")

# ---- per-year fits for realistic uncertainties ----
import datetime as dt
yr=np.array([(dt.datetime(1980,1,6)+dt.timedelta(seconds=float(s))).year for s in t])
res={}
for y in range(2009,2020):
    w=win&(yr==y)[:,None]
    if w.sum()<2000: continue
    bi,bj=np.nonzero(w); il=((lon[bi,bj]-L0)/dg).astype(int); ib=((lat[bi,bj]-B0)/dg).astype(int)
    Ey=np.zeros((nb,nl)); np.add.at(Ey,(ib,il),EXP)
    for sp,A in (('H',H),('O',O)):
        for k in (range(4) if sp=='H' else [1,2,4,5,6]):
            Cy=np.zeros((nb,nl)); np.add.at(Cy,(ib,il),A[bi,k,bj])
            m=Ey>10; r=Cy[m]/Ey[m]; err=np.sqrt(np.maximum(Cy[m],1))/Ey[m]
            try:
                po,_=curve_fit(g2,(LL[m],BB[m]),r,p0=[r.max(),224,4,12,7,np.median(r)],sigma=err,maxfev=20000)
                if 200<po[1]<250 and -20<po[2]<25 and po[0]>0: res.setdefault((sp,k),[]).append((y,po[1],po[2],abs(po[3]),abs(po[4])))
            except Exception: pass
print("\nPer-year fits: mean centre and scatter (standard error of the mean over years)")
for (sp,k),v in sorted(res.items()):
    v=np.array(v); n=len(v)
    print(f"  {sp} step {k+1}: {n:2d} yrs  lon {v[:,1].mean():6.1f} ± {v[:,1].std(ddof=1)/np.sqrt(n):.1f}  lat {v[:,2].mean():+5.1f} ± {v[:,2].std(ddof=1)/np.sqrt(n):.1f}  width lon {v[:,3].mean():4.1f}  lat {v[:,4].mean():4.1f}   (yearly lon range {v[:,1].min():.1f}-{v[:,1].max():.1f})")
np.save('isn_yearly.npy',res,allow_pickle=True)
