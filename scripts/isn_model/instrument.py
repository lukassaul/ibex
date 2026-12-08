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
