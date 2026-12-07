#!/usr/bin/env python3
"""Reduce raw IBEX-Hi files (hihb-n histograms, hide-n direct events) to one compact .npz per half-year.

  python3 scripts/reduce_hi.py 2009A                 # -> data/reduced/hi_2009A.npz
  python3 scripts/reduce_hi.py --check o0011         # print a format summary for one orbit and stop

Hi has 6 energy steps. Histogram coincidence groups (ty low digit, README):
  0 Q-ABC  1 Q-AB  2 Q-BC  3 Q-AC  4 L-ABC  5 L-AB  6 L-BC  7 L-AC      (Q = qualified, L = long-window)
Per block and step we keep: all 8 groups summed into 6 x 60-deg sectors, the Q-ABC (cleanest triple)
group at full 6-deg resolution, RA/Dec of the 60 bins (step 1 only), spacecraft position, and direct-event
counts by coincidence type (16) x 6 sectors. No per-event list (keeps files small).
Hi points 180 deg from Lo: phase 0.0083 is Hi at the NEP.
"""
import argparse, glob, os, sys
import numpy as np

ROOT = "data/raw/Raw_Data_Release_1"


def rows(path):
    with open(path) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            x = line.split()
            yield float(x[0]), float(x[1]), float(x[2]), int(x[3], 16), int(x[4], 16), int(x[5]), float(x[7]), \
                float(x[8]), float(x[9]), float(x[10])


def read_hihb(path):
    a = np.array(list(rows(path)), dtype=float)
    if a.size == 0:
        return None
    t, ra, dec, ty, cnt, ph = a[:, 0], a[:, 1], a[:, 2], a[:, 4].astype(int), a[:, 5], a[:, 6]
    grp = ty & 0xF
    q = grp == 0
    n = q.sum() // 60
    if n == 0:
        return None
    bt = t[q][: n * 60: 60]
    sec = np.clip(np.floor((ph - 0.0083 + 1e-6) * 6).astype(int) % 6, 0, 5)
    blk = np.clip(np.searchsorted(bt, t + 1e-3, side="right") - 1, 0, n - 1)
    G = np.zeros((n, 8, 6), np.float32)
    ok = (grp < 8) & ((ty >> 4) == 1)
    np.add.at(G, (blk[ok], grp[ok], sec[ok]), cnt[ok])
    QABC = cnt[q][: n * 60].reshape(n, 60).astype(np.uint16)
    pos = a[q][: n * 60: 60, 7:10]
    return dict(t=bt, G=G, Q=QABC, ra=ra[q][: n * 60].reshape(n, 60), dec=dec[q][: n * 60].reshape(n, 60), pos=pos)


def de_counts(path, bt):
    C = np.zeros((len(bt), 16, 6), np.uint16)
    if not os.path.exists(path) or len(bt) == 0:
        return C
    a = np.array([(r[0], r[4], r[6]) for r in rows(path)], dtype=float)
    if a.size == 0:
        return C
    j = np.searchsorted(bt, a[:, 0], side="right") - 1
    ok = (j >= 0) & (a[:, 0] < bt[np.clip(j, 0, None)] + 1000)
    typ = a[:, 1].astype(int) & 0xF
    sec = np.clip(np.floor((a[:, 2] - 0.0083 + 1e-6) * 6).astype(int) % 6, 0, 5)
    np.add.at(C, (j[ok], typ[ok], sec[ok]), 1)
    return C


def check(root, orbit):
    d = glob.glob(f"{root}/*/{orbit}")
    if not d:
        sys.exit(f"no folder for {orbit} under {root}")
    d = d[0]
    for f in sorted(glob.glob(f"{d}/{orbit}.hihb-*")) + sorted(glob.glob(f"{d}/{orbit}.hide-*"))[:2]:
        with open(f) as fh:
            head = [next(fh) for _ in range(8)]
        print("==", os.path.basename(f), os.path.getsize(f), "bytes"); print("".join(head[-4:]), end="")
        if "hihb" in f:
            h = read_hihb(f)
            print(f"   blocks {len(h['t'])}, spacing {np.median(np.diff(h['t'])):.1f} s, group totals {h['G'].sum((0,2)).astype(int)}")


def reduce_half(half, root, outdir):
    arcs = sorted(glob.glob(f"{root}/{half}/o*"))
    if not arcs:
        print(f"{half}: no data", file=sys.stderr); return
    K = {k: [] for k in ("t", "orbit", "esa", "G", "Q", "pos", "de")}
    E1 = {k: [] for k in ("t", "orbit", "ra", "dec")}
    for d in arcs:
        orb = os.path.basename(d)
        for esa in range(1, 7):
            hp = f"{d}/{orb}.hihb-{esa}.txt"
            if not os.path.exists(hp):
                continue
            h = read_hihb(hp)
            if h is None:
                continue
            n = len(h["t"])
            K["t"].append(h["t"]); K["orbit"] += [orb] * n; K["esa"].append(np.full(n, esa, "u1"))
            K["G"].append(h["G"].astype(np.uint32)); K["Q"].append(h["Q"]); K["pos"].append(h["pos"].astype("f4"))
            K["de"].append(de_counts(f"{d}/{orb}.hide-{esa}.txt", h["t"]))
            if esa == 1:
                E1["t"].append(h["t"]); E1["orbit"] += [orb] * n
                E1["ra"].append(h["ra"].astype(np.float16)); E1["dec"].append(h["dec"].astype(np.float16))
        print(f"{half} {orb} done", file=sys.stderr, flush=True)
    os.makedirs(outdir, exist_ok=True)
    out = f"{outdir}/hi_{half}.npz"
    np.savez_compressed(out, blk_t=np.concatenate(K["t"]), blk_orbit=np.array(K["orbit"]),
                        blk_esa=np.concatenate(K["esa"]), blk_groups=np.concatenate(K["G"]),
                        blk_QABC=np.concatenate(K["Q"]), blk_pos=np.concatenate(K["pos"]),
                        blk_de=np.concatenate(K["de"]), e1_t=np.concatenate(E1["t"]),
                        e1_orbit=np.array(E1["orbit"]), e1_ra=np.concatenate(E1["ra"]), e1_dec=np.concatenate(E1["dec"]))
    print(f"wrote {out} ({os.path.getsize(out)/1e6:.1f} MB)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("halves", nargs="*")
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--out", default="data/reduced")
    ap.add_argument("--check", metavar="ORBIT")
    a = ap.parse_args()
    if a.check:
        check(a.root, a.check)
    else:
        for h in a.halves:
            reduce_half(h, a.root, a.out)
