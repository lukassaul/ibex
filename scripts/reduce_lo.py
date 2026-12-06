#!/usr/bin/env python3
"""Reduce raw IBEX-Lo files to one compact .npz per half-year, for upload/analysis.

  python3 scripts/reduce_lo.py 2009A 2009B          # -> data/reduced/lo_2009A.npz ...
  python3 scripts/reduce_lo.py --all

Per half-year file contents (arrays aligned on histogram blocks, ~922 s each):
  blk_t[n]            block start MET (s)
  blk_orbit[n]        orbit/arc name, e.g. 'o0011'
  blk_esa[n]          energy step 1..8
  blk_mon[n,15,6]     60-deg monitor counts by TOF coincidence type 0..E and sector
  blk_H[n,60], blk_O[n,60]   6-deg histogram counts (H, O)
  blk_ra[n,60], blk_dec[n,60]  bin centre directions (J2000)
  blk_pos[n,3]        spacecraft position (RE, J2000) at block start, from DEs/HB rows
  de_*                all direct events: met, ra, dec, species, esa, tof_flag, phase
Raw data is not modified. Typical output: tens of MB per half-year.
"""
import argparse, glob, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lo_hist import read_lohb
from lo_events import read_lode

ROOT = "data/raw/Raw_Data_Release_1"


def first_pos(path):
    with open(path) as f:
        for line in f:
            if not line.startswith("#") and line.strip():
                x = line.split()
                return float(x[8]), float(x[9]), float(x[10])
    return (np.nan,) * 3


def pos_track(path):
    """(met, x, y, z) every ~200th histogram row, for interpolation."""
    out = []
    with open(path) as f:
        for i, line in enumerate(f):
            if line.startswith("#") or i % 200:
                continue
            x = line.split()
            out.append((float(x[0]), float(x[8]), float(x[9]), float(x[10])))
    return np.array(out)


def reduce_half(half, root, outdir):
    orbits = sorted(glob.glob(f"{root}/{half}/o*"))
    if not orbits:
        print(f"{half}: no data under {root}/{half}", file=sys.stderr); return
    B = {k: [] for k in ("t", "orbit", "esa", "mon", "H", "O", "ra", "dec", "pos")}
    D = []
    for od in orbits:
        orb = os.path.basename(od)
        for esa in range(1, 9):
            hp, dp = f"{od}/{orb}.lohb-{esa}.txt", f"{od}/{orb}.lode-{esa}.txt"
            if os.path.exists(hp):
                h = read_lohb(hp); n = len(h["t"])
                if n == 0:
                    continue
                tr = pos_track(hp)
                pos = np.stack([np.interp(h["t"], tr[:, 0], tr[:, k]) for k in (1, 2, 3)], 1)
                B["t"].append(h["t"]); B["orbit"] += [orb] * n; B["esa"].append(np.full(n, esa, "u1"))
                B["mon"].append(h["mon"].astype("u4")); B["H"].append(h["H"].astype("u2"))
                B["O"].append(h["O"].astype("u2")); B["ra"].append(h["H_ra"].astype("f4"))
                B["dec"].append(h["H_dec"].astype("f4")); B["pos"].append(pos.astype("f4"))
            if os.path.exists(dp):
                D.append(read_lode(dp))
        print(f"{half} {orb} done", file=sys.stderr)
    de = np.concatenate(D) if D else None
    os.makedirs(outdir, exist_ok=True)
    out = f"{outdir}/lo_{half}.npz"
    np.savez_compressed(
        out,
        blk_t=np.concatenate(B["t"]), blk_orbit=np.array(B["orbit"]), blk_esa=np.concatenate(B["esa"]),
        blk_mon=np.concatenate(B["mon"]), blk_H=np.concatenate(B["H"]), blk_O=np.concatenate(B["O"]),
        blk_ra=np.concatenate(B["ra"]), blk_dec=np.concatenate(B["dec"]), blk_pos=np.concatenate(B["pos"]),
        **({} if de is None else {f"de_{k}": de[k] for k in ("met", "ra", "dec", "species", "esa", "tof_flag", "phase")}),
        de_orbit=np.array([]) if de is None else de["orbit"],
    )
    print(f"wrote {out} ({os.path.getsize(out)/1e6:.1f} MB)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("halves", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--out", default="data/reduced")
    a = ap.parse_args()
    halves = sorted(os.path.basename(p) for p in glob.glob(f"{a.root}/20*")) if a.all else a.halves
    for hlf in halves:
        reduce_half(hlf, a.root, a.out)
