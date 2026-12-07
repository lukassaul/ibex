import numpy as np
def build():
    B=np.load('blocks_2009.npz'); t=B['blk_t']; o=B['blk_orbit']; e=B['blk_esa']
    mon=B['blk_mon'].astype(np.float32); H=B['blk_H'].astype(np.float32); pos=B['blk_pos']
    T,ORB,MON,HH,POS=[],[],[],[],[]
    for orb in sorted(set(o)):
        idx=[np.where((o==orb)&(e==k))[0] for k in range(1,9)]
        n=min(len(i) for i in idx)
        if n<5: continue
        T.append(t[idx[0][:n]]); ORB+= [orb]*n; POS.append(pos[idx[0][:n]])
        MON.append(np.stack([mon[i[:n]] for i in idx],1)); HH.append(np.stack([H[i[:n]] for i in idx],1))
    return dict(t=np.concatenate(T), orbit=np.array(ORB), mon=np.concatenate(MON), H=np.concatenate(HH), pos=np.concatenate(POS))
if __name__=="__main__":
    C=build(); np.savez('cube_2009.npz',**C); print({k:v.shape for k,v in C.items()})
