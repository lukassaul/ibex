import numpy as np, datetime as dt
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
D=np.load('mission_derived.npz'); t,orb,cls,good=D['t'],D['orb'],D['cls'],D['good']
RG=np.load('regions.npz'); reg=RG['region']; TA=np.load('tilt_all.npz'); alpha,flux=TA['alpha'],TA['flux']
Z=np.load('/mnt/user-data/uploads/omni5_2008_2019.npz'); om=Z['met']
def at(k): v=Z[k].astype(float); g=np.isfinite(v); return np.interp(t+461,om[g],v[g])
X_,Y_,Z_=RG['X'],RG['Y'],RG['Z']; ab=np.deg2rad(4)
bsn=np.sqrt(at('bsn_x')**2+at('bsn_y')**2+at('bsn_z')**2)
xa=X_*np.cos(ab)-Y_*np.sin(ab); ya=X_*np.sin(ab)+Y_*np.cos(ab); rho=np.hypot(ya,Z_); s=bsn/(3+23.3/2.16)
xf=xa-3*s; rf=np.hypot(xf,rho); c=xf/rf; d=1+1.16*c; margin=rf-np.where(d>0,s*23.3/np.maximum(d,1e-9),1e3)
mp_ratio=RG['r']/RG['rmp']
year=np.array([(dt.datetime(1980,1,6)+dt.timedelta(seconds=float(x))).year+((dt.datetime(1980,1,6)+dt.timedelta(seconds=float(x))).month-1)/12 for x in t])
regc=np.select([reg=='solar wind',reg=='magnetosheath'],[0,1],2)
F=np.stack([regc,np.clip(margin,-60,60),np.clip(mp_ratio,0,6),np.log10(np.clip(flux,0.05,None)),alpha,np.log10(np.clip(at('P'),0.05,None)),at('B'),year],1)
names=['region','bow-shock margin','r/r_mp','log flux','flow tilt','log Pdyn','|B|','year']
y=(cls=='P').astype(int); m=good&np.isfinite(F).all(1)
p=np.full(len(t),np.nan)
gkf=GroupKFold(n_splits=5); idx=np.where(m)[0]; groups=np.unique(orb,return_inverse=True)[1][idx]
for tr,te in gkf.split(idx,y[idx],groups):
    clf=HistGradientBoostingClassifier(max_iter=300,learning_rate=0.05,max_leaf_nodes=31,categorical_features=[0],l2_regularization=1.0)
    clf.fit(F[idx[tr]],y[idx[tr]]); p[idx[te]]=clf.predict_proba(F[idx[te]])[:,1]
print("out-of-fold AUC (held-out arcs): %.3f"%roc_auc_score(y[m],p[m]))
# calibration
for lo,hi in [(0,.01),(.01,.03),(.03,.1),(.1,.3),(.3,.6),(.6,1)]:
    k=m&(p>=lo)&(p<hi); print(f"  predicted {lo:.2f}-{hi:.2f}: observed {y[k].mean():.3f}  (n={k.sum()})")
np.savez('fit.npz',p=p,margin=margin,regc=regc)
# feature importance via permutation on one fit (quick)
from sklearn.inspection import permutation_importance
clf=HistGradientBoostingClassifier(max_iter=300,learning_rate=0.05,max_leaf_nodes=31,categorical_features=[0],l2_regularization=1.0).fit(F[idx],y[idx])
sub=np.random.default_rng(0).choice(idx,40000,replace=False)
pi=permutation_importance(clf,F[sub],y[sub],scoring='roc_auc',n_repeats=3,random_state=0)
print("permutation importance (drop in AUC):",{n:round(v,3) for n,v in zip(names,pi.importances_mean)})
