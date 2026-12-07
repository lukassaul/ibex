#!/usr/bin/env python3
"""Pack reduced half-year files into ONE compact file for sharing/upload.

  python3 scripts/make_lite.py data/reduced/lo_20*.npz -o data/lo_lite_2009_2019.npz

Keeps per block (15 min x 8 energy steps): time, orbit, step, 60-deg monitors [15 types x 6
sectors], H and O 6-deg histograms, spacecraft position; look directions (RA/Dec, float16) for
step 1 only (identical across steps). Replaces the per-event list with per-block counts of
direct events by species (H, O) x TOF coincidence flag (0..F) x 6 spin sectors.
Typically ~10x smaller than the full files.
"""
import argparse, os, sys
import numpy as np


def lite(path):
    z = np.load(path)
    t, orb, esa = z["blk_t"], z["blk_orbit"], z["blk_esa"]
    n = len(t)
    de_cnt = np.zeros((n, 2, 16, 6), np.uint16)
    if "de_met" in z.files and len(z["de_met"]):
        met, sp, fl, es, ph = z["de_met"], z["de_species"], z["de_tof_flag"], z["de_esa"], z["de_phase"]
        for k in range(1, 9):
            bi = np.where(esa == k)[0]
            if not len(bi):
                continue
            order = np.argsort(t[bi]); bi = bi[order]; bt = t[bi]
            m = es == k
            j = np.searchsorted(bt, met[m], side="right") - 1
            ok = (j >= 0) & (met[m] < bt[np.clip(j, 0, None)] + 1000)
            s = np.where(sp[m] == 2, 0, np.where(sp[m] == 4, 1, -1))
            ok &= s >= 0
            sec = np.clip((ph[m] * 6).astype(int), 0, 5)
            np.add.at(de_cnt, (bi[j[ok]], s[ok], fl[m][ok], sec[ok]), 1)
    e1 = esa == 1
    return dict(blk_t=t, blk_orbit=orb, blk_esa=esa, blk_mon=z["blk_mon"].astype(np.uint32),
                blk_H=z["blk_H"].astype(np.uint16), blk_O=z["blk_O"].astype(np.uint16),
                blk_pos=z["blk_pos"].astype(np.float32), blk_de=de_cnt,
                e1_t=t[e1], e1_orbit=orb[e1],
                e1_ra=z["blk_ra"][e1].astype(np.float16), e1_dec=z["blk_dec"][e1].astype(np.float16))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("-o", "--out", default="data/lo_lite.npz")
    a = ap.parse_args()
    parts = []
    for f in sorted(a.files):
        print("packing", f, file=sys.stderr, flush=True)
        parts.append(lite(f))
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    np.savez_compressed(a.out, **out)
    print(f"wrote {a.out}: {os.path.getsize(a.out)/1e6:.1f} MB, {len(out['blk_t'])} block rows, "
          f"{len(np.unique(out['blk_orbit']))} orbits/arcs")


if __name__ == "__main__":
    main()
