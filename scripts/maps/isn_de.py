import numpy as np, datetime as dt, collections
eps=np.deg2rad(23.4392911)
def ecl(ra,de):
    ra,de=np.deg2rad(ra),np.deg2rad(de); x=np.cos(de)*np.cos(ra); y=np.cos(de)*np.sin(ra); zz=np.sin(de)
    return np.rad2deg(np.arctan2(np.cos(eps)*y+np.sin(eps)*zz,x))%360, np.rad2deg(np.arcsin(np.clip(-np.sin(eps)*y+np.cos(eps)*zz,-1,1)))
def sunlon(t):
    n=(2444244.5+(t-15)/86400)-2451545.0; L=280.460+0.9856474*n; g=np.deg2rad(357.528+0.9856003*n); return (L+1.915*np.sin(g)+0.020*np.sin(2*g))%360
def season(t):
    d=dt.datetime(1980,1,6)+dt.timedelta(seconds=float(t)); return d.year if d.month<=6 else d.year+1
def arcs_from_de(path):
    z=np.load(path); out=[]
    bo,be=z['blk_orbit'],z['blk_esa']; nrow={(a,k):c for (a,k),c in collections.Counter(zip(bo,be)).items()}
    met,sp,es,ra,de,orb=z['de_met'],z['de_species'],z['de_esa'],z['de_ra'],z['de_dec'],z['de_orbit']
    lon,lat=ecl(ra.astype(float),de.astype(float))
    H=(sp==2)
    for a in np.unique(orb):
        m=(orb==a)&H&(lon>185)&(lon<265)&(np.abs(lat)<40)
        if m.sum()<100: continue
        # peak direction: densest 6x6 deg cell of step-2 events in the window
        m2=m&(es==2)
        if m2.sum()<30: continue
        h,xe,ye=np.histogram2d(lon[m2],lat[m2],bins=[np.arange(185,266,6),np.arange(-40,41,6)])
        i,j=np.unravel_index(np.argmax(h),h.shape); pl,pb=(xe[i]+xe[i+1])/2,(ye[j]+ye[j+1])/2
        cone=m&(np.hypot((lon-pl)*np.cos(np.deg2rad(pb)),lat-pb)<8)
        rec=dict(arc=a,t=np.median(met[orb==a]),elon=(sunlon(np.median(met[orb==a]))+180)%360,src='DE')
        for k in (1,2,3): rec[f'c{k}']=int((cone&(es==k)).sum()); rec[f'n{k}']=nrow.get((a,k),0)
        out.append(rec)
    return out
def index12(rows,label):
    S=collections.defaultdict(list)
    for r in rows:
        if r['n1']>0 and r['n2']>0 and r['c2']>20: S[season(r['t'])].append(r)
    res={}
    for s in sorted(S):
        v=sorted(S[s],key=lambda r:r['elon'])
        if len(v)<5: continue
        el=np.array([r['elon'] for r in v]); el=np.where(el<60,el+360,el)
        he=np.array([r['c2']/r['n2'] for r in v]); r12=np.array([(r['c1']/r['n1'])/(r['c2']/r['n2']) for r in v])
        epk=el[np.argmax(he)]; near=np.abs(el-epk)<=6; late=(el>epk+10)&(el<epk+50)
        if late.sum()<2: res[s]=(np.nan,len(v),epk,late.sum()); continue
        res[s]=(np.median(r12[late])/np.median(r12[near]),len(v),epk,late.sum())
    print(f"\n{label}: season  H index (step1/step2, late vs He peak)  arcs  He-peak Earth lon  late arcs")
    for s,(x,n,e,nl) in res.items(): print(f"   {s}   {x:5.2f}   {n:3d}   {e:6.1f}   {nl}")
    return res
hb=[dict(r,src='HB') for r in np.load('isn_arcs.npy',allow_pickle=True) if r['mode']=='nominal']
index12(hb,'Histograms (nominal arcs)')
de=[]
for f in ['lo_2009A_1','lo_2009B_1','lo_2010A','lo_2010B','lo_2016A']: de+=arcs_from_de(f'/mnt/user-data/uploads/{f}.npz')
np.save('isn_de_arcs.npy',de,allow_pickle=True)
index12(de,'Direct events (all arcs, incl. special mode)')
