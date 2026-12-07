import numpy as np, datetime as dt, collections, warnings
from scipy.optimize import curve_fit
warnings.filterwarnings('ignore')
eps=np.deg2rad(23.4392911)
def ecl(ra,de):
    ra,de=np.deg2rad(ra),np.deg2rad(de); x=np.cos(de)*np.cos(ra); y=np.cos(de)*np.sin(ra); zz=np.sin(de)
    return np.rad2deg(np.arctan2(np.cos(eps)*y+np.sin(eps)*zz,x))%360, np.rad2deg(np.arcsin(np.clip(-np.sin(eps)*y+np.cos(eps)*zz,-1,1)))
L0,L1,B0,B1,dg=180,290,-40,44,2.0; nl,nb=int(np.ceil((L1-L0)/dg)),int(np.ceil((B1-B0)/dg))
acc=collections.defaultdict(lambda: [np.zeros((nb,nl)),np.zeros((nb,nl))])   # (season,mode,step) -> counts, rows
def season_of(tt):
    d=dt.datetime(1980,1,6)+dt.timedelta(seconds=float(tt)); return d.year if d.month<=6 else d.year+1
def add_arc(arc,mode,esa,t,H,lon,lat):
    win=(lon>=L0)&(lon<L1)&(lat>=B0)&(lat<B1)
    if not win.any(): return
    s=season_of(t[0])
    # per-block background screen using bins outside the window, step 3 if present else step 1
    ref=3 if (esa==3).any() else 1
    r=esa==ref; offc=H[r][:,~win].sum(1); 
    if len(offc)<5: return
    thr=3*max(np.median(offc),1)
    tb=t[r][offc>thr]                       # bad block times (any step within +-600 s is dropped)
    il=((lon[win]-L0)/dg).astype(int); ib=((lat[win]-B0)/dg).astype(int)
    for k in (1,2,3):
        m=np.where(esa==k)[0]
        if len(m)==0: continue
        if len(tb): m=m[np.min(np.abs(t[m][:,None]-tb[None,:]),1)>600]
        C,R=acc[(s,mode,k)]
        np.add.at(C,(ib,il),H[m][:,win].sum(0)); np.add.at(R,(ib,il),len(m))
# 2009-2010 (nominal) from full files
for f in ['lo_2009A_1','lo_2009B_1','lo_2010A','lo_2010B']:
    z=np.load(f'/mnt/user-data/uploads/{f}.npz'); o,e,t,H=z['blk_orbit'],z['blk_esa'],z['blk_t'],z['blk_H']
    for a in np.unique(o):
        m=o==a; i1=np.where(m&(e==1))[0]
        if not len(i1): continue
        lon,lat=ecl(z['blk_ra'][i1[0]].astype(float),z['blk_dec'][i1[0]].astype(float))
        add_arc(a,'nominal',e[m],t[m],H[m],lon,lat)
z=np.load('/mnt/user-data/uploads/lo_lite_2011_2019.npz'); o,e,t,H=z['blk_orbit'],z['blk_esa'],z['blk_t'],z['blk_H']
nominal=set(np.load('part_2011_2019.npz')['orbit']); e1o=z['e1_orbit']
first={a:i for i,a in reversed(list(enumerate(e1o)))}
order=np.argsort(o,kind='stable'); keys,st=np.unique(o[order],return_index=True); en=np.append(st[1:],len(o))
for a,s0,s1 in zip(keys,st,en):
    if a not in first: continue
    idx=order[s0:s1]; i=first[a]; lon,lat=ecl(z['e1_ra'][i].astype(float),z['e1_dec'][i].astype(float))
    add_arc(a,'nominal' if a in nominal else 'special',e[idx],t[idx],H[idx],lon,lat)
lc=L0+dg*(np.arange(nl)+.5); bc=B0+dg*(np.arange(nb)+.5); LL,BB=np.meshgrid(lc,bc)
def G(l,b,l0,b0,sl,sb): return np.exp(-0.5*(((l-l0)/sl)**2+((b-b0)/sb)**2))
out=[]
print("season mode     He(step3) centre        step-1 H/He     H centre-He centre    step-2 H/He    H centre-He centre")
for s in range(2009,2020):
    modes=[m for m in ('nominal','special') if (s,m,3) in acc]
    if not modes: continue
    mode=max(modes,key=lambda m: acc[(s,m,3)][1].sum())
    C3,R3=acc[(s,mode,3)]; ok=R3>=6
    if ok.sum()<50: continue
    r=C3[ok]/R3[ok]; err=np.sqrt(np.maximum(C3[ok],1))/R3[ok]
    try:
        p3,_=curve_fit(lambda X,A,l0,b0,sl,sb,c: A*G(X[0],X[1],l0,b0,sl,sb)+c,(LL[ok],BB[ok]),r,p0=[np.percentile(r,99),224,4,12,7,np.median(r)],sigma=err,maxfev=40000,bounds=([0,205,-15,4,4,0],[np.inf,245,20,30,25,np.inf]))
    except Exception as ex: print(s,"He fit failed"); continue
    _,l0,b0,sl,sb,_=p3; sl,sb=abs(sl),abs(sb)
    line=f"{s}  {mode:8s} lon {l0:6.1f} lat {b0:+5.1f} w {sl:4.1f}x{sb:3.1f}"
    rec=dict(season=s,mode=mode,l0=l0,b0=b0,sl=sl,sb=sb)
    for k in (1,2):
        if (s,mode,k) not in acc: line+="      --"; continue
        C,R=acc[(s,mode,k)]; ok=R>=6; r=C[ok]/R[ok]; err=np.sqrt(np.maximum(C[ok],1))/R[ok]; X=(LL[ok],BB[ok])
        f=lambda X,aHe,aH,lH,bH,slH,sbH,c: aHe*G(X[0],X[1],l0,b0,sl,sb)+aH*G(X[0],X[1],lH,bH,slH,sbH)+c
        try:
            p,pc=curve_fit(f,X,r,p0=[np.percentile(r,99)*.7,np.percentile(r,99)*.3,l0-8,b0,15,10,np.median(r)],sigma=err,maxfev=40000,
                           bounds=([0,0,l0-40,b0-25,3,3,0],[np.inf,np.inf,l0+15,b0+25,45,40,np.inf]))
            pe=np.sqrt(np.diag(pc))
            # integrated component ratio (Gaussian volume ~ amplitude*sl*sb)
            ratio=p[1]*p[4]*p[5]/(p[0]*sl*sb); 
            chi=np.sum(((r-f(X,*p))/err)**2)/(len(r)-7)
            line+=f"   {ratio:6.3f}  (chi2 {chi:4.1f})  {p[2]-l0:+6.1f} deg"
            rec[f'ratio{k}']=ratio; rec[f'dl{k}']=p[2]-l0; rec[f'chi{k}']=chi
        except Exception as ex: line+="   fit failed"
    print(line); out.append(rec)
np.save('isn_h_seasons.npy',out,allow_pickle=True)
