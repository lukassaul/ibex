import numpy as np, datetime as dt, collections
D=np.load('mission_derived.npz'); t,orb,ar=D['t'],D['orb'],D['ar']; FT=np.load('fit.npz'); p=FT['p']
RG=np.load('regions.npz'); reg=RG['region']; TA=np.load('tilt_all.npz'); alpha,flux,fsec=TA['alpha'],TA['flux'],TA['flow_sec']
ev=np.load('mission_events.npy',allow_pickle=True)
M=np.load('moon.npz') if False else None
rows=[]
for a,b,c,r in ev:
    if c!='P': continue
    k=np.arange(a,b+1); pb=np.nanmean(p[k]); n=len(k)
    rows.append(dict(a=a,b=b,n=n,pbar=pb,exp=np.nansum(p[k]),peak=np.nanmax(ar[k]),reg=collections.Counter(reg[k]).most_common(1)[0][0],
        t=t[a],orb=orb[a],X=RG['X'][a],Y=RG['Y'][a],Z=RG['Z'][a],flux=np.nanmedian(flux[k]),alpha=np.nanmedian(alpha[k])))
pb=np.array([x['pbar'] for x in rows]); n=np.array([x['n'] for x in rows])
print("P events:",len(rows),"; mean model probability over event: median %.2f"%np.median(pb))
for lo,hi in [(0,.02),(.02,.05),(.05,.1),(.1,.3),(.3,1.01)]:
    k=(pb>=lo)&(pb<hi); print(f"  pbar {lo:.2f}-{hi:.2f}: {k.sum():4d} events, of which >=1 h: {(k&(n>=4)).sum()}")
un=[x for x in rows if x['pbar']<0.05 and x['n']>=4]
un.sort(key=lambda x:(x['pbar'],-x['n']))
print("\nUnexplained (model prob < 5%, >= 1 h):",len(un))
print(" start UTC          arc     dur_h  peak  pbar   region        IBEX GSE (X,Y,Z)     flux   tilt")
for x in un[:40]:
    u=dt.datetime(1980,1,6)+dt.timedelta(seconds=float(x['t'])-17)
    print(f" {u:%Y-%m-%d %H:%M}  {x['orb']:7s} {x['n']*922.3/3600:5.1f} {x['peak']:5.1f}  {x['pbar']:.3f}  {x['reg']:13s} ({x['X']:+4.0f},{x['Y']:+4.0f},{x['Z']:+4.0f})   {x['flux']:4.1f}  {x['alpha']:4.1f}")
print("\nby region:",collections.Counter(x['reg'] for x in un)); print("by year:",dict(sorted(collections.Counter((dt.datetime(1980,1,6)+dt.timedelta(seconds=float(x['t']))).year for x in un).items())))
np.save('unexplained.npy',un,allow_pickle=True)
