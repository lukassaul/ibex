"""IBEX-Lo response pieces for the ISN He forward model.
Angular response: triangular in angle from boresight, zero at 7 deg (as in the 2009-era J-LISM model; to be replaced
by the Sokol et al. 2015 collimator transmission). Energy response: flat over the He speed range for now
(to be replaced by Swaczyna et al. 2023 relative in-flight response)."""
import numpy as np

FOV_ZERO_DEG = 7.0


def sample_fov(n, rng):
    """Directions within the FOV, weighted by the triangular response: returns (rho, phi) in radians.
    p(rho) ~ (1 - rho/rho0) * rho  (small-angle solid angle)."""
    rho0 = np.deg2rad(FOV_ZERO_DEG)
    # rejection-free inverse via sampling on a grid
    g = np.linspace(0, rho0, 2001); pdf = (1 - g / rho0) * g; cdf = np.cumsum(pdf); cdf /= cdf[-1]
    rho = np.interp(rng.random(n), cdf, g)
    phi = rng.uniform(0, 2 * np.pi, n)
    return rho, phi


def look_cone(n_look, rho, phi):
    """Rotate FOV samples around boresight unit vector n_look (3,) -> (n,3) unit vectors."""
    a = np.array([0, 0, 1.0]) if abs(n_look[2]) < 0.9 else np.array([1.0, 0, 0])
    u = np.cross(n_look, a); u /= np.linalg.norm(u); w = np.cross(n_look, u)
    return (np.cos(rho)[:, None] * n_look + np.sin(rho)[:, None] * (np.cos(phi)[:, None] * u + np.sin(phi)[:, None] * w))


# ---- Relative in-flight energy response to ISN He (Swaczyna et al. 2023, ApJS 266, 2; Table 1, Eq. 9) ----
# f(x) = A exp(sum_{i=1..6} m_i (ln x)^i), x = E_ESA / E_atom; maximum normalized to 1.
ESA_CENTER_EV = {1: 15.0, 2: 29.0, 3: 55.0, 4: 110.0}
RESPONSE_COEF = {
    16: ([-6.79873, -8.41905, -9.63405, -8.22097, -3.53226, -0.564158], 0.062703),   # PAC 16 kV, seasons 2009-2012
    7:  ([-5.82750, -5.24562, -4.99331, -4.89035, -2.36145, -0.402573], 0.070905),   # PAC 7 kV, seasons 2013-2020
}
HE_MASS_EV = 4.002602 * 931.494e6      # eV/c^2
C_KMS = 299792.458


def he_energy_ev(speed_kms):
    return 0.5 * HE_MASS_EV * (np.asarray(speed_kms) / C_KMS) ** 2


def he_response(esa, speed_kms, pac_kv):
    """Relative response of ESA step `esa` (1-4) to He atoms of the given speed in the IBEX frame."""
    m, A = RESPONSE_COEF[pac_kv]
    lx = np.log(ESA_CENTER_EV[esa] / he_energy_ev(speed_kms))
    return A * np.exp(sum(mi * lx ** (i + 1) for i, mi in enumerate(m)))


def pac_for_season(season):
    return 16 if season <= 2012 else 7
