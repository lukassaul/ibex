"""Interstellar neutral helium at 1 AU: analytic Kepler back-mapping + Liouville + ionization survival.

Units: km, s, km/s. Frame: heliocentric ecliptic J2000 (x to vernal equinox, z to ecliptic north).
He feels no radiation pressure; ionization rate scales as 1/r^2 (beta0 at 1 AU).
"""
import numpy as np

MU = 1.32712440018e11          # km^3/s^2, GM_sun
AU = 1.495978707e8             # km
KB_OVER_MHE = 1.380649e-23 / (4.002602 * 1.66053907e-27) / 1e6   # (km/s)^2 per K for He


def unit(lon_deg, lat_deg):
    l, b = np.deg2rad(lon_deg), np.deg2rad(lat_deg)
    return np.stack([np.cos(b) * np.cos(l), np.cos(b) * np.sin(l), np.sin(b)], -1)


def v_inf_and_survival(r, v, beta0=1.0e-7):
    """r, v: (...,3) position (km) and heliocentric velocity (km/s) at the detector.
    Returns the velocity at infinity on the INCOMING branch (...,3), and the survival probability.
    Bound or numerically degenerate orbits get NaN."""
    rn = np.linalg.norm(r, axis=-1, keepdims=True)
    E = 0.5 * np.sum(v * v, -1, keepdims=True) - MU / rn
    h = np.cross(r, v); hn = np.linalg.norm(h, axis=-1, keepdims=True)
    evec = np.cross(v, h) / MU - r / rn; e = np.linalg.norm(evec, axis=-1, keepdims=True)
    ok = (E > 0) & (e > 1)
    eh = evec / np.where(e > 0, e, 1); hh = h / np.where(hn > 0, hn, 1); qh = np.cross(hh, eh)
    sin_ninf = np.sqrt(np.clip(1 - 1 / e**2, 0, None))
    vinf = (MU / np.where(hn > 0, hn, 1)) * (sin_ninf * eh + (e - 1 / e) * qh)
    # true anomaly at the detector, and angle swept since infinity
    cosn = np.sum(eh * r / rn, -1, keepdims=True); sinn = np.sum(qh * r / rn, -1, keepdims=True)
    nu = np.arctan2(sinn, cosn); ninf = np.arccos(np.clip(-1 / e, -1, 1))
    swept = nu + ninf
    surv = np.exp(-beta0 * AU**2 * swept / np.where(hn > 0, hn, 1))
    vinf = np.where(ok, vinf, np.nan); surv = np.where(ok, surv, 0.0)
    return vinf, surv[..., 0]


def f_lism(vinf, V_vec, T):
    """Drifting Maxwellian at infinity (unnormalized density), V_vec = bulk velocity of the inflow (km/s)."""
    vth2 = 2 * KB_OVER_MHE * T
    d = vinf - V_vec
    return np.exp(-np.sum(d * d, -1) / vth2) / (np.pi * vth2) ** 1.5


def inflow_vector(lon, lat, V):
    """Flow arrives FROM (lon, lat): bulk velocity points the opposite way."""
    return -V * unit(lon, lat)
