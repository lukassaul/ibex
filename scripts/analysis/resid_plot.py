import numpy as np, gc, sys, datetime as dt, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0,'/home/claude/ibex/scripts'); import moon
D=np.load('mission_derived.npz'); t,orb,tot,base,R=D['t'],D['orb'],D['tot'],D['base'],D['R']
FT=np.load('fit.npz'); p=FT['p']; TA=np.load('tilt_all.npz'); fsec,flux,alpha,G=TA['flow_sec'],TA['flux'],TA['alpha'],TA['G']
P=[np.load(f'part_{x}.npz') for x in ['lo_2009A_1','lo_2009B_1','lo_2010A','lo_2010B','2011_2019']]
tt=np.concatenate([p_['t'] for p_ in P]); o=np.argsort(tt,kind='stable')
g=np.concatenate([p_['mon'][:,:,0,:].sum(1) for p_ in P])[o].astype(float)
Hs=np.concatenate([p_['H'].sum(2) for p_ in P])[o].astype(float)
pos=np.concatenate([p_['pos'] for p_ in P])[o].astype(float); del P; gc.collect()
un=np.load('unexplained.npy',allow_pickle=True)
# direction diagnostics for all unexplained
keys,inv=np.unique(orb,return_inverse=True); gm=np.zeros_like(g)
for i in range(len(keys)): m=inv==i; gm[m]=np.median(g[m],0)
eps=np.deg2rad(23.4392911)
print(" arc     start           peak-sec flow-sec rel  earth-sec  moon_deg")
for x in un:
    k=np.arange(x['a'],x['b']+1); ex=(g[k]-gm[k]).clip(0).sum(0); s=int(np.argmax(ex)); i=k[np.argmax(ex.sum() and (g[k]-gm[k]).clip(0).sum(1))]
    Gi=G[i]; E=-pos[i]/np.linalg.norm(pos[i])
    # Earth direction to GSE not needed: compare in J2000 using V6 from G? G is GSE; convert E (J2000) to GSE quickly
    n_=(2444244.5+(t[i]+461-15)/86400)-2451545.0; L=np.deg2rad(280.460+0.9856474*n_); gg=np.deg2rad(357.528+0.9856003*n_)
    lam=L+np.deg2rad(1.915)*np.sin(gg)+np.deg2rad(0.020)*np.sin(2*gg)
    def gse(v):
        e=np.array([v[0],np.cos(eps)*v[1]+np.sin(eps)*v[2],-np.sin(eps)*v[1]+np.cos(eps)*v[2]])
        return np.array([e[0]*np.cos(lam)+e[1]*np.sin(lam),-e[0]*np.sin(lam)+e[1]*np.cos(lam),e[2]])
    Eg=gse(E); esec=int(np.argmax(Gi@Eg))
    mv=moon.moon_eq(t[i]+461)-pos[i]; Mg=gse(mv/np.linalg.norm(mv)); mang=np.rad2deg(np.arccos(np.clip(np.max(Gi@Mg),-1,1)))
    x.update(sec=s,fsec=int(fsec[i]),esec=esec,moon=mang)
for x in un[:20]:
    u=dt.datetime(1980,1,6)+dt.timedelta(seconds=float(x['t'])-17)
    print(f" {x['orb']:7s} {u:%Y-%m-%d %H:%M}   {x['sec']}       {x['fsec']}      {(x['sec']-x['fsec'])%6}     {x['esec']}       {x['moon']:5.0f}")
import collections
sw=[x for x in un if x['reg']=='solar wind']; ms=[x for x in un if x['reg']=='magnetosphere']
print("solar-wind unexplained: peak sector rel. to flow-tilt sector:",np.bincount([(x['sec']-x['fsec'])%6 for x in sw],minlength=6), " peak==Earth sector:",sum(x['sec']==x['esec'] for x in sw),"/",len(sw)," Moon<10deg:",sum(x['moon']<10 for x in sw))
print("magnetosphere unexplained: peak==Earth sector:",sum(x['sec']==x['esec'] for x in ms),"/",len(ms))
np.save('unexplained.npy',un,allow_pickle=True)
pick=['o0232a','o0166b','o0051','o0211a']
sel=[]
for pk in pick:
    c=[x for x in un if x['orb']==pk]; sel.append(max(c,key=lambda x:x['n']))
BS=922.3
fig,ax=plt.subplots(len(sel),3,figsize=(17,3.2*len(sel)),constrained_layout=True)
for r,x in enumerate(sel):
    m=np.where(orb==x['orb'])[0]; T=(t[m]-t[x['a']])/3600; dur=x['n']*BS/3600
    a=ax[r,0]; a.semilogy(T,tot[m].sum(1),'k',lw=.8); a.semilogy(T,base[m].sum(1),color='0.6',ls='--',lw=.8); a.axvspan(0,dur,color='C3',alpha=.15)
    a2=a.twinx(); a2.plot(T,p[m],color='C1',lw=.7); a2.set_ylim(0,1); a2.set_ylabel('model P(event)',color='C1',fontsize=8)
    u=dt.datetime(1980,1,6)+dt.timedelta(seconds=float(x['t'])-17)
    a.set_title(f"{x['orb']} {u:%Y-%m-%d %H:%M} UTC, {x['reg']}, IBEX GSE ({x['X']:+.0f},{x['Y']:+.0f},{x['Z']:+.0f}), mean model P {x['pbar']:.3f}",fontsize=9,loc='left'); a.set_ylabel('monitor rate (s$^{-1}$)')
    ex=(g[m]-np.median(g[m],0))/BS; Te=np.append(T,T[-1]+BS/3600)
    a=ax[r,1]; a.pcolormesh(Te,np.arange(7)*60,ex.T,cmap='magma',vmin=0,vmax=np.percentile(ex,99.5)); a.set_yticks(range(0,361,60)); a.set_ylabel('spin angle from SEP (deg)')
    a.plot(T,fsec[m]*60+30,'c.',ms=1.5,label='flow-tilt sector'); a.legend(fontsize=7,loc='upper right',markerscale=6)
    for v in (0,dur): a.axvline(v,color='w',lw=.5)
    a=ax[r,2]; a.semilogy(T,Hs[m][:,:3].sum(1)/BS+1e-4,'C0',lw=.8,label='H 15-55 eV'); a.semilogy(T,Hs[m][:,6:].sum(1)/BS+1e-4,'C3',lw=.8,label='H 0.9-1.8 keV'); a.axvspan(0,dur,color='C3',alpha=.12); a.legend(fontsize=7)
    a3=a.twinx(); a3.plot(T,flux[m],color='C2',lw=.6); a3.set_ylabel('SW flux (1e8)',color='C2',fontsize=8)
for a in ax[-1]: a.set_xlabel('hours from event start')
fig.savefig('unexplained_events.png',dpi=88)
