import sys; sys.path.insert(0,'.'); import numpy as np, time
from core import unit, AU
from rate import rate
VE=29.78
t0=time.time()
elons=np.arange(110,171,2.0); psis=np.arange(60,121,2.0)
R=np.zeros((len(elons),len(psis))); look_lon=np.zeros_like(R); look_lat=np.zeros_like(R)
for i,L in enumerate(elons):
    rE=AU*unit(L,0); ev=unit(L+90,0); z=np.array([0,0,1.0])
    for j,psi in enumerate(psis):
        n=np.cos(np.deg2rad(psi))*z+np.sin(np.deg2rad(psi))*ev       # scan circle perpendicular to the Sun line
        R[i,j]=rate(rE,VE*ev,n,nfov=300,nw=50)
        look_lon[i,j]=np.rad2deg(np.arctan2(n[1],n[0]))%360; look_lat[i,j]=np.rad2deg(np.arcsin(n[2]))
i,j=np.unravel_index(np.argmax(R),R.shape)
print(f"model peak: Earth lon {elons[i]:.0f} deg, look direction lon {look_lon[i,j]:.1f}, lat {look_lat[i,j]:+.1f}  ({time.time()-t0:.0f}s)")
prof=R.max(1); print("peak rate vs Earth lon (normalized):"," ".join(f"{L:.0f}:{p/prof.max():.2f}" for L,p in zip(elons,prof)))
# latitude of the peak along the scan for each Earth longitude
print("peak latitude along scan:"," ".join(f"{L:.0f}:{look_lat[k,np.argmax(R[k])]:+.0f}" for k,L in enumerate(elons) if k%3==0))
np.savez('test_season.npz',R=R,elons=elons,psis=psis)
