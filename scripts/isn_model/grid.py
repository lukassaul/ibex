"""chi^2 surface in (lambda_inf, V_inf) per season, profiling beta_inf and T with a local 3x3 quadratic.
Usage: python3 grid.py arcs.npy season out.npz [fsys]
"""
import sys, time
import numpy as np
from scipy.optimize import minimize
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from fitmodel import Season

LAM = np.arange(250.0, 264.01, 0.5)
VEL = np.arange(21.0, 31.01, 0.5)


def profile(S, lam, V, b0, T0, fs, db=0.4, dT=700.0):
    bs = b0 + db * np.array([-1, 0, 1]); Ts = T0 + dT * np.array([-1, 0, 1])
    X = np.array([[S.chi2((lam, b, V, T), fsys=fs) for T in Ts] for b in bs])
    # quadratic surface in (u, v) = ((b-b0)/db, (T-T0)/dT)
    u, v = np.meshgrid([-1, 0, 1], [-1, 0, 1], indexing='ij'); u, v, y = u.ravel(), v.ravel(), X.ravel()
    A = np.column_stack([np.ones(9), u, v, u * u, v * v, u * v]); c = np.linalg.lstsq(A, y, rcond=None)[0]
    H = np.array([[2 * c[3], c[5]], [c[5], 2 * c[4]]])
    if np.all(np.linalg.eigvalsh(H) > 0):
        uv = np.clip(np.linalg.solve(H, -c[1:3]), -1.5, 1.5)
    else:
        i = np.argmin(y); uv = np.array([u[i], v[i]], float)
    b, T = b0 + uv[0] * db, max(T0 + uv[1] * dT, 2000.0)
    x2 = S.chi2((lam, b, V, T), fsys=fs)
    if x2 > y.min(): i = np.argmin(y); b, T, x2 = b0 + u[i] * db, T0 + v[i] * dT, y.min()
    return x2, b, T


def run(arcs, season, fs=0.05, lam=LAM, vel=VEL):
    S = Season([a for a in arcs if a['season'] == season])
    r = minimize(lambda p: S.chi2(p, fsys=fs), [255.7, 5.04, 26.6, 7350], method='Nelder-Mead',
                 options=dict(xatol=1e-3, fatol=1e-2, maxiter=800))
    best = r.x; x2min = r.fun
    X2 = np.full((len(lam), len(vel)), np.nan); B = X2.copy(); TT = X2.copy()
    for i, l in enumerate(lam):
        b0, T0 = best[1], best[3]
        # march outward from the best-fit speed so the profiled (beta, T) track smoothly
        j0 = int(np.argmin(np.abs(vel - best[2])))
        for order in (range(j0, len(vel)), range(j0 - 1, -1, -1)):
            b, T = b0, T0 * (vel[j0] / best[2]) ** 2
            for j in order:
                x2, b, T = profile(S, l, vel[j], b, T, fs)
                X2[i, j], B[i, j], TT[i, j] = x2, b, T
    ndof = len(S.c) - 4 - 2 - len(S.arcs)
    return dict(lam=lam, vel=vel, chi2=X2, beta=B, T=TT, best=best, chi2min=min(x2min, np.nanmin(X2)),
                ndof=ndof, season=season, narcs=len(S.arcs), nbins=len(S.c), fsys=fs)


if __name__ == '__main__':
    arcs = np.load(sys.argv[1], allow_pickle=True); season = int(sys.argv[2])
    fs = float(sys.argv[4]) if len(sys.argv) > 4 else 0.05
    t = time.time(); res = run(arcs, season, fs)
    np.savez(sys.argv[3], **res)
    print(season, 'best', np.round(res['best'], 2), 'chi2/ndof', round(res['chi2min'], 1), res['ndof'],
          'arcs', res['narcs'], f'{time.time() - t:.0f}s')
