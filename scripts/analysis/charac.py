import numpy as np, gc, collections
D=np.load('mission_derived.npz'); t,orb,tot,base,ar,good,quiet=D['t'],D['orb'],D['tot'],D['base'],D['ar'],D['good'],D['quiet']
los=np.load('los.npy',allow_pickle=True); pd=np.load('pdirs.npy',allow_pickle=True)
P=[np.load(f'part_{x}.npz') for x in ['lo_2009A_1','lo_2009B_1','lo_2010A','lo_2010B','2011_2019']]
tt=np.concatenate([p['t'] for p in P]); o=np.argsort(tt,kind='stable')
Hs=np.concatenate([p['H'].sum(2) for p in P])[o].astype(np.float32)   # [n,8]
Os=np.concatenate([p['O'].sum(2) for p in P])[o].astype(np.float32)
DE=np.concatenate([p['de'] for p in P])[o]                            # [n,8,2,16]
del P; gc.collect()
BS=922.3; n=len(t)
keys,inv=np.unique(orb,return_inverse=True)
qH=np.zeros_like(Hs); qO=np.zeros_like(Os)
for i in range(len(keys)):
    m=inv==i; q=m&quiet
    if q.sum()>=5: qH[m]=Hs[q].mean(0); qO[m]=Os[q].mean(0)
    else: qH[m]=np.nan; qO[m]=np.nan
alltot=tot.sum(1); allbase=base.sum(1)
def group(l):
    if l['pX']>0: return 'dayside'
    if l['earth_sector'] and l['tail']: return 'tail'
    if abs(l['lat'])>45: return 'highlat'
    return 'other'
G=collections.defaultdict(list)
for x,l in zip(pd,los): G[group(l)].append((x['i0'],x['i1']))
G['ALL']=[(x['i0'],x['i1']) for x in pd]
E_keV=np.array([0.015,0.029,0.055,0.11,0.209,0.439,0.872,1.821])
res={}
for g,evs in G.items():
    peaks=[];durs=[];mspec=np.zeros(8);hspec=np.zeros(8);ospec=np.zeros(8);rise=[];fall=[];Hg=np.zeros(16);Og=np.zeros(16);prof=[]
    for a,b in evs:
        k=np.arange(a,b+1); pk=k[np.argmax(ar[k])]
        peaks.append(ar[pk]); durs.append(len(k)*BS/3600)
        mspec+=(tot[k]-base[k]).sum(0)*BS
        if np.isfinite(qH[a,0]):
            hspec+=(Hs[k]-qH[k]).sum(0); ospec+=(Os[k]-qO[k]).sum(0)
        Hg+=DE[k][:,:,0,:].sum((0,1)); Og+=DE[k][:,:,1,:].sum((0,1))
        rise.append((pk-a+0.5)*BS/3600); fall.append((b-pk+0.5)*BS/3600)
        w=np.arange(pk-24,pk+25)
        if w[0]>=0 and w[-1]<n and (orb[w]==orb[pk]).all():
            prof.append((alltot[w]-allbase[w])/max(alltot[pk]-allbase[pk],1e-9))
    res[g]=dict(n=len(evs),peaks=np.array(peaks),durs=np.array(durs),mspec=mspec,hspec=hspec,ospec=ospec,rise=np.array(rise),fall=np.array(fall),Hg=Hg,Og=Og,prof=np.array(prof))
np.save('charac.npy',res,allow_pickle=True)
for g in ['ALL','tail','highlat','dayside','other']:
    r=res[g]; p=r['peaks']; d=r['durs']
    print(f"\n== {g}: n={r['n']}")
    print(f"  peak/baseline: median {np.median(p):.2f}, p90 {np.percentile(p,90):.2f}, max {p.max():.1f}")
    print(f"  duration h: median {np.median(d):.1f}, p90 {np.percentile(d,90):.1f};  rise median {np.median(r['rise']):.2f} h, decay median {np.median(r['fall']):.2f} h; frac rise<decay {np.mean(r['rise']<r['fall']):.2f}")
    m=r['mspec']; h=r['hspec']; oo=r['ospec']
    print("  monitor excess by step (frac):",np.round(m/m.sum(),3))
    print("  H excess by step (frac):     ",np.round(h/max(h.sum(),1),3), " total",int(h.sum()))
    print("  O excess by step (frac):     ",np.round(oo/max(abs(oo).sum(),1),3)," total",int(oo.sum()), " O/H %.3f"%(oo.sum()/max(h.sum(),1)))
    print(f"  H golden frac {r['Hg'][0]/r['Hg'].sum():.3f}, O golden frac {r['Og'][0]/r['Og'].sum():.3f}")
# power-law check on amplitudes (excess ratio p-1) and durations, ALL
for name,v in [('amplitude (peak/baseline - 1)',res['ALL']['peaks']-1),('duration (h)',res['ALL']['durs'])]:
    v=np.sort(v[v>0]); xmin=np.percentile(v,30); vv=v[v>=xmin]
    alpha=1+len(vv)/np.sum(np.log(vv/xmin))   # MLE (Clauset)
    print(f"\n{name}: power-law MLE index above x_min={xmin:.2f}: alpha={alpha:.2f} (n={len(vv)})")
