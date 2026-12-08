#!/usr/bin/env python3
"""Extract per-arc interstellar-flow peak counts from reduced Lo files (direct events), for the interstellar H study.
Output is tiny (one row per arc), so it can be shared instead of the full .npz.

  python3 scripts/maps/isn_arc_extract.py data/reduced/lo_2013A.npz data/reduced/lo_2014A.npz data/reduced/lo_2015A.npz -o isn_arcs_2013_2015.csv

Per arc: H direct events within 8 deg of the densest 6x6 deg cell of step-2 events inside the flow window
(ecliptic lon 185-265, |lat| < 40), counted for steps 1-3, plus the number of histogram rows per step (exposure proxy).
"""
import argparse, collections, csv
import numpy as np

EPS = np.deg2rad(23.4392911)


def ecl(ra, de):
    ra, de = np.deg2rad(ra), np.deg2rad(de)
    x, y, z = np.cos(de) * np.cos(ra), np.cos(de) * np.sin(ra), np.sin(de)
    lon = np.rad2deg(np.arctan2(np.cos(EPS) * y + np.sin(EPS) * z, x)) % 360
    lat = np.rad2deg(np.arcsin(np.clip(-np.sin(EPS) * y + np.cos(EPS) * z, -1, 1)))
    return lon, lat


def sunlon(t):
    n = (2444244.5 + (t - 15) / 86400) - 2451545.0
    L = 280.460 + 0.9856474 * n
    g = np.deg2rad(357.528 + 0.9856003 * n)
    return (L + 1.915 * np.sin(g) + 0.020 * np.sin(2 * g)) % 360


def arcs(path):
    z = np.load(path)
    nrow = collections.Counter(zip(z["blk_orbit"], z["blk_esa"]))
    met, sp, es, orb = z["de_met"], z["de_species"], z["de_esa"], z["de_orbit"]
    lon, lat = ecl(z["de_ra"].astype(float), z["de_dec"].astype(float))
    inwin = (sp == 2) & (lon > 185) & (lon < 265) & (np.abs(lat) < 40)
    for a in np.unique(orb):
        ma = orb == a
        m = ma & inwin
        m2 = m & (es == 2)
        if m.sum() < 100 or m2.sum() < 30:
            continue
        h, xe, ye = np.histogram2d(lon[m2], lat[m2], bins=[np.arange(185, 266, 6), np.arange(-40, 41, 6)])
        i, j = np.unravel_index(np.argmax(h), h.shape)
        pl, pb = (xe[i] + xe[i + 1]) / 2, (ye[j] + ye[j + 1]) / 2
        cone = m & (np.hypot((lon - pl) * np.cos(np.deg2rad(pb)), lat - pb) < 8)
        tmed = float(np.median(met[ma]))
        row = dict(arc=a, t=tmed, elon=(sunlon(tmed) + 180) % 360, peak_lon=pl, peak_lat=pb)
        for k in (1, 2, 3):
            row[f"c{k}"] = int((cone & (es == k)).sum())
            row[f"n{k}"] = int(nrow.get((a, k), 0))
        yield row


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("-o", "--out", default="isn_arcs.csv")
    a = ap.parse_args()
    rows = []
    for f in a.files:
        r = list(arcs(f)); rows += r
        print(f"{f}: {len(r)} arcs viewing the flow")
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(f"wrote {a.out} ({len(rows)} rows)")
