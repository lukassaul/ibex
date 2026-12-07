import numpy as np, sys
sys.path.insert(0,'/home/claude/ibex/scripts'); import moon
D=np.load('mission_derived.npz'); t=D['t']; orb=D['orb']
pos={(o,int(round(x))):j for j,(o,x) in enumerate(zip(orb,t))}
V6=np.full((len(t),6,3),np.nan,np.float32)
def fill(oo,ttt,ra,dec):
    js=[];rows=[]
    for n_,(a,b) in enumerate(zip(oo,np.round(ttt).astype(np.int64))):
        j=pos.get((a,int(b)))
        if j is not None: js.append(j); rows.append(n_)
    for c0 in range(0,len(js),20000):
        jj=js[c0:c0+20000]; rr=rows[c0:c0+20000]
        v=moon.radec_to_vec(ra[rr].astype(float),dec[rr].astype(float)).reshape(len(rr),6,10,3).mean(2)
        V6[jj]=v/np.linalg.norm(v,axis=-1,keepdims=True)
for f in ['lo_2009A_1','lo_2009B_1','lo_2010A','lo_2010B']:
    z=np.load(f'/mnt/user-data/uploads/{f}.npz'); m=z['blk_esa']==1; fill(z['blk_orbit'][m],z['blk_t'][m],z['blk_ra'][m],z['blk_dec'][m])
z=np.load('/mnt/user-data/uploads/lo_lite_2011_2019.npz'); fill(z['e1_orbit'],z['e1_t'],z['e1_ra'],z['e1_dec'])
eps=np.deg2rad(23.4392911); tm=t+461
n=(2444244.5+(tm-15)/86400)-2451545.0; L=np.deg2rad(280.460+0.9856474*n); gg=np.deg2rad(357.528+0.9856003*n)
lam=L+np.deg2rad(1.915)*np.sin(gg)+np.deg2rad(0.020)*np.sin(2*gg)
e=np.stack([V6[...,0],np.cos(eps)*V6[...,1]+np.sin(eps)*V6[...,2],-np.sin(eps)*V6[...,1]+np.cos(eps)*V6[...,2]],-1)
ll=lam[:,None]; G=np.stack([e[...,0]*np.cos(ll)+e[...,1]*np.sin(ll),-e[...,0]*np.sin(ll)+e[...,1]*np.cos(ll),e[...,2]],-1)
ax=np.cross(G[:,0],G[:,2]); nn=np.linalg.norm(ax,axis=1,keepdims=True); ax=ax/np.where(nn>0,nn,np.nan); ax*=np.sign(ax[:,0])[:,None]
Z=np.load('/mnt/user-data/uploads/omni5_2008_2019.npz'); om=Z['met']
def at(k): v=Z[k].astype(float); g=np.isfinite(v); return np.interp(tm,om[g],v[g])
Vf=np.stack([at('Vx'),at('Vy'),at('Vz')],1); src=-Vf/np.linalg.norm(Vf,axis=1,keepdims=True)
alpha=np.rad2deg(np.arccos(np.clip((src*ax).sum(1),-1,1)))
perp=src-(src*ax).sum(1,keepdims=True)*ax; perp/=np.linalg.norm(perp,axis=1,keepdims=True)
flow_sec=np.argmax(np.einsum('msk,mk->ms',np.nan_to_num(G),perp),1)
flux=at('N')*np.linalg.norm(Vf,axis=1)*1e5/1e8
np.savez('tilt_all.npz',alpha=alpha,flow_sec=flow_sec,flux=flux,G=G.astype(np.float32))
print("alpha finite",np.isfinite(alpha).mean(),"median",np.nanmedian(alpha))
