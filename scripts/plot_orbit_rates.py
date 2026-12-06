"""Rates vs time for one orbit/ESA: H, O (histograms + DEs) and the 15 monitor channels."""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from lo_hist import read_lohb
from lo_events import read_lode

hb_path, de_path, out = sys.argv[1], sys.argv[2], sys.argv[3]
title = sys.argv[4] if len(sys.argv) > 4 else ""
h = read_lohb(hb_path); e = read_lode(de_path)
t0 = h["t"][0]; T = (h["t"] - t0) / 3600; dt = h["block_s"]
edges = np.append(h["t"], h["t"][-1] + dt)

fig, ax = plt.subplots(3, 1, figsize=(11, 10), sharex=True, constrained_layout=True)
for sp, code, col in (("H", 2, "C0"), ("O", 4, "C1")):
    ax[0].step(T, h[sp].sum(1) / dt, where="post", color=col, label=f"{sp} histogram")
    de = np.histogram(e["met"][e["species"] == code], edges)[0]
    ax[0].step(T, de / dt, where="post", color=col, ls=":", label=f"{sp} direct events")
ax[0].set_ylabel("rate (s$^{-1}$)"); ax[0].set_yscale("symlog", linthresh=1e-3); ax[0].legend(ncol=2, fontsize=8)

M = h["mon"].sum(2) / dt
labels = {0: "0 golden triple", 6: "6 double a,b0,b3", 13: "D double a,c", 14: "E single b0,b3"}
for k in range(15):
    ax[1].plot(T, M[:, k], lw=1.6 if k in labels else 0.6, label=labels.get(k, f"{k:X}"))
ax[1].set_yscale("log"); ax[1].set_ylabel("monitor rate (s$^{-1}$)"); ax[1].legend(ncol=5, fontsize=7)

tot = M.sum(1)
frac = np.where(tot > 0.5 * np.median(tot), M[:, 0] / np.maximum(tot, 1e-9), np.nan)
ax[2].plot(T, frac, color="k", label="golden-triple fraction of all monitor counts")
ax[2].set_ylabel("fraction"); ax[2].set_xlabel("hours since first block"); ax[2].legend(fontsize=8)
fig.suptitle(title)
fig.savefig(out, dpi=110)
print("saved", out)
