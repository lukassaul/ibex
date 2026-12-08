"""Count-rate model for one look direction: integrate f(u + w) over arrival directions in the FOV and speeds."""
import numpy as np
from core import v_inf_and_survival, f_lism, inflow_vector, AU
from instrument import sample_fov, look_cone


def rate(r_ibex, u_ibex, n_look, lon=255.7, lat=5.04, V=26.6, T=7350.0, beta0=1.0e-7,
         wmin=30.0, wmax=120.0, nw=60, nfov=400, rng=None):
    """Relative count rate (arbitrary units) for boresight n_look (unit, ecliptic). Atoms ARRIVE from the look
    direction, i.e. move with velocity w = -|w| * d relative to IBEX for each FOV direction d."""
    rng = rng or np.random.default_rng(0)
    rho, phi = sample_fov(nfov, rng)
    d = look_cone(n_look, rho, phi)                          # (nfov,3)
    ws = np.linspace(wmin, wmax, nw); dw = ws[1] - ws[0]
    W = -ws[:, None, None] * d[None, :, :]                  # (nw,nfov,3) velocity relative to IBEX
    v = u_ibex[None, None, :] + W                           # heliocentric velocity
    r = np.broadcast_to(r_ibex, v.shape)
    vinf, surv = v_inf_and_survival(r, v, beta0)
    f = np.nan_to_num(f_lism(vinf, inflow_vector(lon, lat, V), T)) * surv
    # flux through aperture: f * |w| * w^2 dw dOmega (dOmega folded into FOV sampling)
    return float(np.sum(f * ws[:, None] ** 3) * dw / nfov)
