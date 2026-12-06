"""Load IBEX-Lo raw histogram files (lohb-n).

Each 922 s block (64 spins) holds:
  ty 81 : H counts, 60 x 6-deg spin-phase bins
  ty 82 : O counts, 60 x 6-deg bins
  ty C0..CE : 60-deg monitors, 6 sectors, one per TOF coincidence type 0..E
              (pre-species-selection; ch E1)
Counts are approximate (telemetry compression).
"""
import numpy as np


def read_lohb(path):
    t, ty, c, ph, ra, dec = [], [], [], [], [], []
    with open(path) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            x = line.split()
            t.append(float(x[0])); ra.append(float(x[1])); dec.append(float(x[2]))
            ty.append(int(x[4], 16)); c.append(int(x[5])); ph.append(float(x[7]))
    t, ty, c, ph = map(np.asarray, (t, ty, c, ph))
    ra, dec = np.asarray(ra), np.asarray(dec)
    out = {}
    nH, nO = (ty == 0x81).sum() // 60, (ty == 0x82).sum() // 60
    nmin = min(nH, nO)   # keep H and O aligned on the same blocks
    for name, code in (("H", 0x81), ("O", 0x82)):
        m = ty == code
        n = nmin
        out[name] = c[m][: n * 60].reshape(n, 60)
        out[name + "_ra"] = ra[m][: n * 60].reshape(n, 60)
        out[name + "_dec"] = dec[m][: n * 60].reshape(n, 60)
    out["t"] = t[ty == 0x81][::60][: len(out["H"])]
    mon = (ty >> 4) == 0xC
    nb = len(out["t"])
    M = np.zeros((nb, 15, 6))
    tm, cm, km = t[mon], c[mon], ty[mon] & 0xF
    blk = np.clip(np.searchsorted(out["t"], tm + 1e-3, side="right") - 1, 0, nb - 1)
    sec = np.round((ph[mon] - 0.0083) * 6).astype(int) % 6
    np.add.at(M, (blk, km, sec), cm)
    out["mon"] = M          # [block, coincidence type 0..14, 60-deg sector]
    out["block_s"] = float(np.median(np.diff(out["t"])))
    return out
