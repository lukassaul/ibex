#!/usr/bin/env python3
"""First-pass search for short enhancements in reduced IBEX-Lo files.

  python3 scripts/find_events.py data/reduced/lo_2009A.npz [...] > events.csv

Per orbit and energy step, each block's total monitor rate and golden-triple
fraction are compared with that orbit's median. Flags blocks where the total
rate is > RATE_X times the median AND the golden fraction rises (particle-like),
then merges adjacent flagged blocks into events.
"""
import sys
import numpy as np

RATE_X, GOLD_DF, MIN_FILL = 1.5, 0.02, 0.5


def events(f):
    z = np.load(f)
    t, orb, esa, mon = z["blk_t"], z["blk_orbit"], z["blk_esa"], z["blk_mon"].astype(float)
    H, O, pos = z["blk_H"], z["blk_O"], z["blk_pos"]
    dt = 922.3
    for o in np.unique(orb):
        for e in range(1, 9):
            m = np.where((orb == o) & (esa == e))[0]
            if len(m) < 10:
                continue
            tot = mon[m].sum((1, 2)); gold = mon[m, 0].sum(1)
            med = np.median(tot)
            good = tot > MIN_FILL * med
            frac = np.where(good, gold / np.maximum(tot, 1), np.nan)
            fmed = np.nanmedian(frac)
            flag = good & (tot > RATE_X * med) & (frac > fmed + GOLD_DF)
            i = 0
            while i < len(m):
                if not flag[i]:
                    i += 1; continue
                j = i
                while j + 1 < len(m) and flag[j + 1]:
                    j += 1
                sl = slice(i, j + 1); k = m[sl]
                peak = k[np.argmax(tot[sl])]
                sec = mon[peak, 0]
                r = float(np.linalg.norm(pos[peak]))
                yield (o, e, t[k[0]], t[k[-1]] + dt, j - i + 1, tot[sl].max() / med / 1,
                       np.nanmax(frac[sl]) - fmed, H[k].sum(), O[k].sum(), int(np.argmax(sec)), r)
                i = j + 1


print("orbit,esa,met_start,met_end,n_blocks,peak_rate_over_median,gold_frac_rise,H_counts,O_counts,peak_sector,R_RE")
for f in sys.argv[1:]:
    for ev in events(f):
        print("%s,%d,%.1f,%.1f,%d,%.2f,%.3f,%d,%d,%d,%.1f" % ev)
