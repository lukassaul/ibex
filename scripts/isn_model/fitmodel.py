"""Per-arc, per-bin ISN He forward model with precomputed trajectories, and per-season chi^2 surfaces.

Model for bin j of arc i:
  mu_ij = N_s * E_i * sum_{fov, w} tau(fov) * R_2(w) * w^3 dw * S(r, v) * f_LISM(v_inf(r, v); lambda, beta, V, T) + b_i E_i
with v = u_IBEX - w d (atoms arrive FROM look direction d). Kepler back-mapping (core.py), He survival
exp(-beta0 r_E^2 theta / h), step-2 energy response (Swaczyna et al. 2023 ApJS 266 2), collimator approximated
after Sokol et al. 2015 (three 7-deg quadrants + one high-resolution quadrant, hexagonal pyramids rotated 15 deg),
6-deg spin-bin smearing along the scan. N_s per season (profiled). Background b_i from bins > 50 deg from the peak.
Variance: mu + (f_sys mu)^2.
"""
import numpy as np
from core import v_inf_and_survival, unit, KB_OVER_MHE
from instrument import he_response, pac_for_season

# He ionization rate at 1 AU (s^-1), rough season means (photo + electron impact); a systematic to vary later
BETA0 = {2009: .60e-7, 2010: .65e-7, 2011: .80e-7, 2012: .95e-7, 2013: 1.0e-7, 2014: 1.05e-7, 2015: 1.0e-7,
         2016: .85e-7, 2017: .75e-7, 2018: .68e-7, 2019: .65e-7}


def hexpyr(x, y, rho0, rot=15.0):
    """Hexagonal pyramid transmission, zero at apothem distance rho0 (deg), rotated by rot."""
    r = np.hypot(x, y); ph = np.rad2deg(np.arctan2(y, x)) - rot
    a = np.deg2rad(((ph % 60) - 30))
    return np.clip(1 - r * np.cos(a) / rho0, 0, None)


def collimator_samples(step=0.75, rmax=13.0):
    g = np.arange(-rmax, rmax + 1e-9, step)
    X, Y = np.meshgrid(g, g, indexing='ij'); X, Y = X.ravel(), Y.ravel()
    T = 3 * 0.688 * hexpyr(X, Y, 7.0) + 0.75 * 0.617 * hexpyr(X, Y, 3.5)
    T[np.hypot(X, Y) > 9.0] = 0
    # smear by the 6-deg spin bin along the scan direction (x)
    G = T.reshape(len(g), len(g)); S = np.zeros_like(G); k = int(round(3 / step))
    for s in range(-k, k + 1):
        S += np.roll(G, s, axis=0) * (0.5 if abs(s) == k else 1.0)
    S = S.ravel(); keep = S > 1e-3 * S.max()
    return X[keep], Y[keep], S[keep] / S[keep].sum()


WS = np.arange(36.0, 111.0, 3.0)
WB = (251.57, 11.95, 11.28, 9480.0)   # Kubiak et al. 2016 Warm Breeze: lon, lat, V, T


class Season:
    def __init__(self, arcs, ref=(255.7, 5.04, 26.6, 7350.0), frac_min=0.0, fstep=1.5, use_wb=True, win=40.0):
        self.season = arcs[0]['season']; self.pac = pac_for_season(self.season)
        X, Y, W = collimator_samples(step=fstep)
        resp = he_response(2, WS, self.pac) * WS**3 * (WS[1] - WS[0])
        b0 = BETA0[self.season]
        self.arcs = []
        for a in arcs:
            ax = a['axis']; e1 = np.array([0, 0, 1.0]) - ax[2] * ax; e1 /= np.linalg.norm(e1); e2 = np.cross(ax, e1)
            psi = np.deg2rad(a['psi'])
            n = np.cos(psi)[:, None] * e1 + np.sin(psi)[:, None] * e2          # boresights (60,3)
            s = -np.sin(psi)[:, None] * e1 + np.cos(psi)[:, None] * e2         # scan direction
            far = np.rad2deg(np.arccos(np.clip(n @ unit(224.0, 4.0), -1, 1))) > 50
            bkg = np.median(a['counts'][far]) / a['expo']
            ang = np.rad2deg(np.arccos(np.clip(n @ unit(224.0, 4.0), -1, 1)))
            if ang.min() > 50: continue
            near = np.where(ang < ang.min() + win)[0]
            xr, yr = np.deg2rad(X), np.deg2rad(Y)
            d = (n[near, None, :] + xr[None, :, None] * s[near, None, :] + yr[None, :, None] * ax[None, None, :])
            d /= np.linalg.norm(d, axis=-1, keepdims=True)                        # (nb, nf, 3)
            v = a['u'][None, None, None, :] - WS[None, None, :, None] * d[:, :, None, :]   # (nb,nf,nw,3)
            r = np.broadcast_to(a['r'], v.shape)
            vinf, surv = v_inf_and_survival(r, v, b0)
            wt = W[None, :, None] * resp[None, None, :] * surv
            ok = np.isfinite(vinf[..., 0]) & (wt > 0)
            self.arcs.append(dict(arc=a['arc'], bins=near, c=a['counts'][near], E=a['expo'], b=bkg,
                                  vinf=np.where(ok[..., None], vinf, 0).astype(np.float32).reshape(len(near), -1, 3),
                                  wt=np.where(ok, wt, 0).astype(np.float32).reshape(len(near), -1)))
        # bin selection by reference-model signal
        m = self.shapes(*ref); mx = max(x.max() for x in m)
        for A, mi in zip(self.arcs, m):
            sel = mi > frac_min * mx
            for k in ('bins', 'c', 'vinf', 'wt'): A[k] = A[k][sel]
        self.arcs = [A for A in self.arcs if len(A['c']) > 0]
        self.c = np.concatenate([A['c'] for A in self.arcs]); self.E = np.concatenate([np.full(len(A['c']), A['E']) for A in self.arcs])
        self.b = np.concatenate([np.full(len(A['c']), A['b'] * A['E']) for A in self.arcs])
        self.V = np.concatenate([A['vinf'] for A in self.arcs]); self.Wt = np.concatenate([A['wt'] for A in self.arcs])
        self.arc_idx = np.concatenate([np.full(len(A['c']), i) for i, A in enumerate(self.arcs)])
        # Warm Breeze (secondary He), fixed shape after Kubiak et al. 2016; amplitude free per season
        self.m_wb = self.model_unit(*WB) if use_wb else np.zeros(len(self.c))

    def shapes(self, lon, lat, V, T):
        U = (-V * unit(lon, lat)).astype(np.float32); vth2 = 2 * KB_OVER_MHE * T
        out = []
        for A in self.arcs:
            dd = A['vinf'] - U; f = np.exp(-np.sum(dd * dd, -1) / vth2) / (np.pi * vth2) ** 1.5
            out.append(np.sum(A['wt'] * f, -1))
        return out

    def model_unit(self, lon, lat, V, T):
        U = (-V * unit(lon, lat)).astype(np.float32); vth2 = np.float32(2 * KB_OVER_MHE * T)
        dd = self.V - U
        f = np.exp(-np.einsum('ijk,ijk->ij', dd, dd) / vth2)
        return np.einsum('ij,ij->i', self.Wt, f) / (np.pi * vth2) ** 1.5 * self.E

    def chi2(self, p, fsys=0.0, mask=None, return_mu=False):
        """Linear parameters: N_primary, N_WB (season) and a constant background per arc, all >= 0 (weighted NNLS)."""
        from scipy.optimize import nnls
        m1 = self.model_unit(*p); m2 = self.m_wb; c = self.c
        ai = self.arc_idx; E = self.E
        if mask is not None: m1, m2, c, ai, E = m1[mask], m2[mask], c[mask], ai[mask], E[mask]
        na = self.arc_idx.max() + 1
        B = np.zeros((len(c), na)); B[np.arange(len(c)), ai] = E / E.max()
        M = np.column_stack([m1 / m1.max(), m2 / max(m2.max(), 1e-300), B])
        var = np.maximum(c, 1.0) + (fsys * c) ** 2
        for _ in range(3):
            w = 1 / np.sqrt(var); N, _ = nnls(M * w[:, None], c * w)
            mu = M @ N; var = np.maximum(mu + (fsys * mu) ** 2, 1.0)
        x2 = float(np.sum((c - mu) ** 2 / var))
        return (x2, N, mu) if return_mu else x2
