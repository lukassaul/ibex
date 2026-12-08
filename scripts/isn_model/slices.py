"""Smooth chi^2 tube per season: at each V_inf, a parabola in lambda_inf from 5 fully profiled points (beta, T via
Nelder-Mead), so chi2(lambda, V) = chi2_min(V) + ((lambda - lambda0(V)) / sigma(V))^2 * scale.
Usage: python3 slices.py arcs.npy season out.npz [fsys]"""
import sys, time
import numpy as np
from scipy.optimize import minimize
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import fitmodel
fitmodel.WS = np.arange(36.0, 111.0, 2.0)          # finer speed sampling for the final surfaces
from fitmodel import Season

MU = 1.32712440018e11; R0 = 1.495978707e8
arcs = np.load(sys.argv[1], allow_pickle=True); season = int(sys.argv[2])
fs = float(sys.argv[4]) if len(sys.argv) > 4 else 0.05
t0 = time.time()
S = Season([a for a in arcs if a['season'] == season], fstep=1.0)
VEL = np.arange(20.0, 33.01, 0.5)


def prof(l, V, x0):
    x0 = np.asarray(x0, float)
    r = minimize(lambda q: S.chi2((l, q[0], V, q[1]), fsys=fs), x0, method='Nelder-Mead',
                 options=dict(xatol=5e-3, fatol=5e-3, initial_simplex=[x0, x0 + [0.25, 0], x0 + [0, 400]]))
    return r.fun, r.x


def tube(V, off=-1.9, lpk=222.0):
    return lpk + np.rad2deg(np.arcsin(MU / (MU + R0 * V**2))) + off


res = []
lam0 = None; x0 = None
j0 = int(np.argmin(np.abs(VEL - 26.0)))
out = {}
for order in (range(j0, len(VEL)), range(j0 - 1, -1, -1)):
    lam_c = None
    for j in order:
        V = VEL[j]
        lc = tube(V) if lam_c is None else lam_c + (tube(V) - tube(VEL[j - 1 if order.step == 1 else j + 1]))
        xs = np.array([5.0, 7350.0 * (V / 26.6) ** 2]) if x0 is None else x0
        for it in range(4):
            L = lc + np.array([-0.5, -0.25, 0, 0.25, 0.5])
            P = [prof(l, V, xs) for l in L]; c = np.array([p[0] for p in P])
            k = np.argmin(c); xs = P[k][1]
            if 0 < k < 4: break
            lc = L[k]
        a, b, cc = np.polyfit(L - lc, c, 2)
        l0 = lc - b / (2 * a) if a > 0 else L[k]
        cmin = cc - b * b / (4 * a) if a > 0 else c[k]
        out[j] = (V, l0, a, cmin, *xs)
        lam_c = l0; x0 = xs
    x0 = out[j0][4:6]
rows = np.array([out[j] for j in sorted(out)])
ndof = len(S.c) - 4 - 2 - len(S.arcs)
np.savez(sys.argv[3], V=rows[:, 0], lam0=rows[:, 1], curv=rows[:, 2], chi2min=rows[:, 3], beta=rows[:, 4],
         T=rows[:, 5], ndof=ndof, season=season, narcs=len(S.arcs), fsys=fs)
i = np.argmin(rows[:, 3])
print(season, f'best V={rows[i,0]} lam={rows[i,1]:.2f} chi2/ndof={rows[i,3]/ndof:.2f} {time.time()-t0:.0f}s')
