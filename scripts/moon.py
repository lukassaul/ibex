"""Low-precision geocentric Moon position (Meeus ch. 47 main terms, ~0.3 deg, ~0.5% distance).
moon_eq(met) -> geocentric unit-free vector in Earth radii, J2000-ish equatorial (precession ignored, <0.15 deg for 2009-2019)."""
import numpy as np
RE_KM = 6378.137
GPS0_JD = 2444244.5  # 1980-01-06 00:00 UTC


def _jd(met):
    return GPS0_JD + (np.asarray(met) - 15.0) / 86400.0   # ~15 s GPS-UTC near 2009


def moon_eq(met):
    T = (_jd(met) - 2451545.0) / 36525.0
    d = np.deg2rad
    Lp = d(218.3164477 + 481267.88123421 * T)
    D = d(297.8501921 + 445267.1114034 * T)
    M = d(357.5291092 + 35999.0502909 * T)
    Mp = d(134.9633964 + 477198.8675055 * T)
    F = d(93.2720950 + 483202.0175233 * T)
    lon = Lp + d(6.288774 * np.sin(Mp) + 1.274027 * np.sin(2*D - Mp) + 0.658314 * np.sin(2*D)
                 + 0.213618 * np.sin(2*Mp) - 0.185116 * np.sin(M) - 0.114332 * np.sin(2*F)
                 + 0.058793 * np.sin(2*D - 2*Mp) + 0.057066 * np.sin(2*D - M - Mp)
                 + 0.053322 * np.sin(2*D + Mp) + 0.045758 * np.sin(2*D - M))
    lat = d(5.128122 * np.sin(F) + 0.280602 * np.sin(Mp + F) + 0.277693 * np.sin(Mp - F)
            + 0.173237 * np.sin(2*D - F) + 0.055413 * np.sin(2*D - Mp + F) + 0.046271 * np.sin(2*D - Mp - F))
    dist = (385000.56 - 20905.355 * np.cos(Mp) - 3699.111 * np.cos(2*D - Mp)
            - 2955.968 * np.cos(2*D) - 569.925 * np.cos(2*Mp)) / RE_KM
    eps = d(23.4392911)
    x = dist * np.cos(lat) * np.cos(lon)
    y = dist * np.cos(lat) * np.sin(lon)
    z = dist * np.sin(lat)
    return np.stack([x, y*np.cos(eps) - z*np.sin(eps), y*np.sin(eps) + z*np.cos(eps)], -1)


def radec_to_vec(ra, dec):
    ra, dec = np.deg2rad(ra), np.deg2rad(dec)
    return np.stack([np.cos(dec)*np.cos(ra), np.cos(dec)*np.sin(ra), np.sin(dec)], -1)
