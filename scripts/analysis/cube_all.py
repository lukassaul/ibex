import numpy as np, sys, gc
sys.path.insert(0,'/home/claude/ibex/scripts'); from make_lite import lite
def index(o,e,t):
    order=np.lexsort((t,e,o)); oo,ee,tt=o[order],e[order],t[order]
    keys,starts=np.unique(oo,return_index=True); ends=np.append(starts[1:],len(oo))
    R=[];ORB=[];skip=[]
    for arc,a,b in zip(keys,starts,ends):
        c=np.bincount(ee[a:b],minlength=9)[1:]
        if c.min()<10 or c.max()!=c.min(): skip.append(arc); continue
        rows=order[a:b].reshape(8,c[0]); d=np.median(np.diff(t[rows[0]]))
        if not 800<d<1000: skip.append(arc); continue
        R.append(rows); ORB+=[arc]*c[0]
    return R,ORB,skip
parts=[]
def do(get, keys, tag):
    o,e,t=get('blk_orbit'),get('blk_esa'),get('blk_t')
    R,ORB,skip=index(o,e,t)
    out=dict(t=np.concatenate([t[r[0]] for r in R]),orbit=np.array(ORB))
    for k,dt_ in keys:
        a=get(k)
        if k=='blk_de': a=a.sum(-1)        # drop sector dim for DEs: [n,2,16]
        if k=='blk_pos': out['pos']=np.concatenate([a[r[0]] for r in R]).astype(np.float32)
        else: out[k[4:]]=np.concatenate([np.stack([a[x] for x in r],1) for r in R]).astype(dt_)
        del a; gc.collect()
    np.savez(f'part_{tag}.npz',**out); print(tag,len(out['t']),"blocks, skipped",len(skip),flush=True); return skip
keys=[('blk_pos',None),('blk_mon',np.uint32),('blk_H',np.uint16),('blk_O',np.uint16),('blk_de',np.uint16)]
allskip=[]
for f in ['lo_2009A_1','lo_2009B_1','lo_2010A','lo_2010B']:
    L=lite(f'/mnt/user-data/uploads/{f}.npz'); allskip+=do(lambda k:L[k],keys,f); del L; gc.collect()
z=np.load('/mnt/user-data/uploads/lo_lite_2011_2019.npz')
allskip+=do(lambda k:z[k],keys,'2011_2019')
np.save('skipped.npy',np.array(allskip)); print("skipped total",len(allskip))
