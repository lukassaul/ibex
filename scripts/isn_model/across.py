"""Across-tube coordinate: profile chi^2 in lambda_inf at FIXED V_inf (beta, T profiled with Nelder-Mead).
A season-to-season change in this lambda is motion across the degeneracy tube.
Usage: python3 across.py arcs.npy season out.npz [V=26.6] [fsys=0.05]"""
import sys
import numpy as np
from scipy.optimize import minimize
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from fitmodel import Season

arcs = np.load(sys.argv[1], allow_pickle=True); season = int(sys.argv[2])
V = float(sys.argv[4]) if len(sys.argv) > 4 else 26.6
fs = float(sys.argv[5]) if len(sys.argv) > 5 else 0.05
S = Season([a for a in arcs if a['season'] == season])
lams = np.arange(251.0, 261.01, 0.25); out = []
x0 = np.array([5.0, 7350.0 * (V / 26.6) ** 2])
for l in lams:
    r = minimize(lambda q: S.chi2((l, q[0], V, q[1]), fsys=fs), x0, method='Nelder-Mead',
                 options=dict(xatol=1e-2, fatol=1e-2, initial_simplex=[x0, x0 + [0.3, 0], x0 + [0, 500]]))
    out.append((r.fun, *r.x)); x0 = r.x
out = np.array(out)
ndof = len(S.c) - 4 - 2 - len(S.arcs)
np.savez(sys.argv[3], lam=lams, chi2=out[:, 0], beta=out[:, 1], T=out[:, 2], V=V, ndof=ndof, season=season)
i = np.argmin(out[:, 0]); sc = out[i, 0] / ndof
D = (out[:, 0] - out[i, 0]) / sc; ok = D < 1
print(season, f'V={V}: lam={lams[i]:.2f} 1sig=[{lams[ok].min():.2f},{lams[ok].max():.2f}] beta={out[i,1]:.2f} T={out[i,2]:.0f} chi2/ndof={sc:.2f}')
