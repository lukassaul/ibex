"""Destriped (orbit-normalised, latitude-flattened) IBEX-Lo H maps and ribbon-band profiles for every energy step.
Usage: python3 ribbon_steps.py maps_orbnorm.npz out_prefix"""
import sys, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter
z = np.load(sys.argv[1]); C, E = z['C'].copy(), z['E'].copy()
lon = (np.arange(60) + 0.5) * 6; lat = -90 + (np.arange(30) + 0.5) * 6; LON, LAT = np.meshgrid(lon, lat)
def unit(l, b):
    l, b = np.deg2rad(l), np.deg2rad(b); return np.stack([np.cos(b) * np.cos(l), np.cos(b) * np.sin(l), np.sin(b)], -1)
P = unit(LON, LAT); CEN = (219.2, 39.9)
th = np.rad2deg(np.arccos(np.clip(P @ unit(*CEN), -1, 1)))
isn = np.rad2deg(np.arccos(np.clip(P @ unit(224.0, 4.0), -1, 1))) < 25
mask = isn | (np.abs(LAT) > 60)
EKEV = [0.015, 0.029, 0.055, 0.11, 0.21, 0.44, 0.87, 1.8]
bins = np.arange(0, 181, 4.0); bc = 0.5 * (bins[1:] + bins[:-1])

def rel_map(side, k):
    R = np.where(E[side, k] > 0, C[side, k] / np.where(E[side, k] > 0, E[side, k], 1), np.nan)
    Rm = np.where(mask, np.nan, R)
    return R / np.nanmedian(Rm, axis=1, keepdims=True)          # latitude-flattened

def prof(Rr, Ec, cen):
    t = np.rad2deg(np.arccos(np.clip(P @ unit(*cen), -1, 1))); ok = ~mask & np.isfinite(Rr) & (Ec > 0)
    k = np.digitize(t[ok], bins) - 1
    w = np.bincount(k, Ec[ok], len(bc)); return np.bincount(k, Rr[ok] * Ec[ok], len(bc)) / np.maximum(w, 1e-9), w

def band(r, w):
    on = (bc > 66) & (bc < 82); sb = (((bc > 50) & (bc < 66)) | ((bc > 82) & (bc < 98))) & (w > 0)
    a, b = np.polyfit(bc[sb], r[sb], 1); return np.sum((r[on] - (a * bc[on] + b)) * w[on]) / np.sum(w[on])

rng = np.random.default_rng(1)
ctrl = [(l, b) for l, b in zip(rng.uniform(0, 360, 600), rng.uniform(-50, 50, 600))
        if np.rad2deg(np.arccos(unit(l, b) @ unit(*CEN))) > 40 and np.rad2deg(np.arccos(-unit(l, b) @ unit(*CEN))) > 40][:200]

def show(ax, M, title):
    disp = np.roll(M[:, ::-1], 15, axis=1)
    sm = uniform_filter(np.nan_to_num(disp, nan=1.0), size=(2, 2), mode='wrap')
    im = ax.imshow(np.where(np.isfinite(disp), sm, np.nan), origin='lower', extent=[0, 360, -90, 90], cmap='magma',
                   vmin=0.6, vmax=1.5, aspect='auto')
    a = np.linspace(0, 2 * np.pi, 600); cz = unit(*CEN); u = np.cross(cz, [0, 0, 1.0]); u /= np.linalg.norm(u); w = np.cross(cz, u)
    pts = np.cos(np.deg2rad(74.5)) * cz + np.sin(np.deg2rad(74.5)) * (np.cos(a)[:, None] * u + np.sin(a)[:, None] * w)
    x = (450 - np.rad2deg(np.arctan2(pts[:, 1], pts[:, 0]))) % 360; y = np.rad2deg(np.arcsin(pts[:, 2]))
    x[np.abs(np.diff(x, prepend=x[0])) > 180] = np.nan
    ax.plot(x, y, color='cyan', lw=0.7, alpha=0.8)
    ax.axhline(60, color='w', lw=0.4, ls=':'); ax.axhline(-60, color='w', lw=0.4, ls=':')
    ax.set_xticks([0, 90, 180, 270, 360]); ax.set_xticklabels(['90', '0', '270', '180', '90'], fontsize=7)
    ax.tick_params(labelsize=7); ax.set_title(title, fontsize=8.5)
    return im

fig, axs = plt.subplots(4, 4, figsize=(15, 11), constrained_layout=True)
fig2, bxs = plt.subplots(2, 4, figsize=(15, 6), constrained_layout=True)
print('step  E(keV)  side      band excess   control rank (of 200)')
for k in range(8):
    for side, nm in ((0, 'ram'), (1, 'anti-ram')):
        M = rel_map(side, k)
        im = show(axs[(k // 4) * 2 + side, k % 4], M, f'step {k+1} ({EKEV[k]*1e3:.0f} eV) {nm}' if EKEV[k] < 0.2 else f'step {k+1} ({EKEV[k]:.2f} keV) {nm}')
        r, w = prof(M, E[side, k], CEN); ex = band(r, w)
        exc = np.array([band(*prof(M, E[side, k], c)) for c in ctrl])
        rank = np.mean(exc >= ex)
        print(f'{k+1}     {EKEV[k]:5.3f}   {nm:8s}  {ex:+6.3f}        {rank:.3f}')
        ax = bxs[side, k // 2] if False else None
    # profiles: one panel per step pair below
for k in range(8):
    ax = bxs[k // 4, k % 4]
    for side, nm, c in ((0, 'ram', 'C3'), (1, 'anti-ram', 'C0')):
        M = rel_map(side, k); r, w = prof(M, E[side, k], CEN)
        ax.plot(bc, r, 'o-', ms=2.5, lw=1, color=c, label=nm)
    ax.axvspan(66, 82, color='C1', alpha=0.15); ax.set_xlim(20, 140); ax.set_ylim(0.6, 1.5); ax.grid(alpha=.3)
    ax.set_title(f'step {k+1} ({EKEV[k]*1e3:.0f} eV)' if EKEV[k] < 0.2 else f'step {k+1} ({EKEV[k]:.2f} keV)', fontsize=9)
    if k % 4 == 0: ax.set_ylabel('flattened rate')
    if k >= 4: ax.set_xlabel('angle from ribbon centre (deg)')
    if k == 0: ax.legend(fontsize=7)
fig.colorbar(im, ax=axs, shrink=0.5, label='rate / latitude-row median')
fig.suptitle('IBEX-Lo H 2009–2015, destriped (per-orbit normalised, latitude-flattened); cyan: ribbon circle (Funsten+ 2013); dotted: |lat|=60° mask', fontsize=10)
fig2.suptitle('Profiles around the ribbon centre, every energy step (shaded: ribbon band)', fontsize=10)
fig.savefig(sys.argv[2] + '_maps.png', dpi=100); fig2.savefig(sys.argv[2] + '_profiles.png', dpi=105)
