import numpy as np, datetime as dt, collections
eps=np.deg2rad(23.4392911)
def ecl(ra,de):
    ra,de=np.deg2rad(ra),np.deg2rad(de); x=np.cos(de)*np.cos(ra); y=np.cos(de)*np.sin(ra); zz=np.sin(de)
    return np.rad2deg(np.arctan2(np.cos(eps)*y+np.sin(eps)*zz,x))%360, np.rad2deg(np.arcsin(np.clip(-np.sin(eps)*y+np.cos(eps)*zz,-1,1)))
def sunlon(t):
    n=(2444244.5+(t-15)/86400)-2451545.0; L=280.460+0.9856474*n; g=np.deg2rad(357.528+0.9856003*n); return (L+1.915*np.sin(g)+0.020*np.sin(2*g))%360
rows=[]
def do_arc(arc,mode,esa,t,H,lon,lat):
    win=(lon>185)&(lon<265)&(np.abs(lat)<40)
    if win.sum()<3 or not (esa==3).any(): return
    m3=esa==3; prof=H[m3][:,win].sum(0)
    if prof.sum()<50: return
    # background screen: blocks whose off-window counts (step 3) exceed 3x arc median
    off=H[m3][:,~win].sum(1); bad=t[m3][off>3*max(np.median(off),1)]
    jpk=np.argsort(prof)[-3:]; cols=np.where(win)[0][jpk]          # 3 brightest bins along the scan (step 3)
    rec=dict(arc=arc,mode=mode,t=np.median(t),elon=(sunlon(np.median(t))+180)%360,peaklon=lon[cols].mean(),peaklat=lat[cols].mean())
    for k in (1,2,3):
        m=np.where(esa==k)[0]
        if len(bad): m=m[np.min(np.abs(t[m][:,None]-bad[None,:]),1)>600]
        rec[f'c{k}']=H[m][:,cols].sum(); rec[f'n{k}']=len(m)
        rec[f'bg{k}']=np.median(H[m][:,~win].mean(1)) if len(m) else np.nan
    rows.append(rec)
for f in ['lo_2009A_1','lo_2009B_1','lo_2010A','lo_2010B']:
    z=np.load(f'/mnt/user-data/uploads/{f}.npz'); o,e,t,H=z['blk_orbit'],z['blk_esa'],z['blk_t'],z['blk_H']
    for a in np.unique(o):
        m=o==a; i1=np.where(m&(e==1))[0]
        if len(i1): do_arc(a,'nominal',e[m],t[m],H[m].astype(float),*ecl(z['blk_ra'][i1[0]].astype(float),z['blk_dec'][i1[0]].astype(float)))
z=np.load('/mnt/user-data/uploads/lo_lite_2011_2019.npz'); o,e,t,H=z['blk_orbit'],z['blk_esa'],z['blk_t'],z['blk_H']
nominal=set(np.load('part_2011_2019.npz')['orbit']); e1o=z['e1_orbit']; first={a:i for i,a in reversed(list(enumerate(e1o)))}
order=np.argsort(o,kind='stable'); keys,st=np.unique(o[order],return_index=True); en=np.append(st[1:],len(o))
for a,s0,s1 in zip(keys,st,en):
    if a in first:
        idx=order[s0:s1]; i=first[a]
        do_arc(a,'nominal' if a in nominal else 'special',e[idx],t[idx],H[idx].astype(float),*ecl(z['e1_ra'][i].astype(float),z['e1_dec'][i].astype(float)))
np.save('isn_arcs.npy',rows,allow_pickle=True)
print("arcs viewing the peak with step 3:",len(rows))
