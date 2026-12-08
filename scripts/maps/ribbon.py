"""Search for the IBEX ribbon in IBEX-Lo H maps (nominal-mode seasons 2009-2015, background-cleaned blocks).
Profile of rate vs angle from the ribbon centre, with matched controls around random centres.
Usage: python3 ribbon.py maps.npz out_prefix"""
import sys
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

z = np.load(sys.argv[1]); C, E = z['C'], z['E']            # C[side, step, lat, lon], E[side, lat, lon]
lon = (np.arange(60) + 0.5) * 6; lat = -90 + (np.arange(30) + 0.5) * 6
LON, LAT = np.meshgrid(lon, lat)


def unit(l, b):
    l, b = np.deg2rad(l), np.deg2rad(b); return np.stack([np.cos(b) * np.cos(l), np.cos(b) * np.sin(l), np.sin(b)], -1)


P = unit(LON, LAT)
CEN = (219.2, 39.9)                      # Funsten et al. 2013 ribbon centre (ecliptic J2000)
isn = np.rad2deg(np.arccos(np.clip(P @ unit(224.0, 4.0), -1, 1))) < 25   # mask ISN / secondary
STEPS = {5: '0.21 keV', 6: '0.44 keV', 7: '0.87 keV', 8: '1.8 keV'}
bins = np.arange(0, 181, 4.0); bc = 0.5 * (bins[1:] + bins[:-1])


def profile(Cm, Em, cen, mask):
    th = np.rad2deg(np.arccos(np.clip(P @ unit(*cen), -1, 1)))
    k = np.digitize(th, bins) - 1; ok = mask & (Em > 0)
    c = np.bincount(k[ok], Cm[ok], len(bc)); e = np.bincount(k[ok], Em[ok], len(bc))
    return c, e


def excess(c, e):
    """counts in 66-82 deg vs straight line through sidebands 50-66 and 82-98 deg; returns (frac excess, z)."""
    r = np.where(e > 0, c / np.where(e > 0, e, 1), np.nan)
    on = (bc > 66) & (bc < 82); sb = ((bc > 50) & (bc < 66)) | ((bc > 82) & (bc < 98))
    ok = sb & np.isfinite(r)
    if ok.sum() < 3 or not np.isfinite(r[on]).all(): return np.nan, np.nan
    a, b = np.polyfit(bc[ok], r[ok], 1, w=np.sqrt(np.maximum(c[ok], 1)) / np.maximum(r[ok], 1e-9))
    pred = (a * bc[on] + b) * e[on]; obs = c[on].sum()
    return obs / pred.sum() - 1, (obs - pred.sum()) / np.sqrt(pred.sum())


rng = np.random.default_rng(1)
# control centres: same latitude band as the ribbon centre, longitudes spread away from it (>60 deg)
ctrl = [(l, b) for l, b in zip(rng.uniform(0, 360, 400), rng.uniform(25, 55, 400))
        if np.rad2deg(np.arccos(unit(l, b) @ unit(*CEN))) > 60][:120]
fig, axs = plt.subplots(2, 4, figsize=(15, 6.8), constrained_layout=True)
print('step  side   ribbon excess   z     controls: mean, sd of z   rank')
for col, s in enumerate(STEPS):
    for side, nm in ((0, 'ram'), (1, 'anti-ram')):
        Cm, Em = C[side, s - 1], (E[side, s - 1] if E.ndim == 4 else E[side])
        c, e = profile(Cm, Em, CEN, ~isn); fr, zr = excess(c, e)
        zc = np.array([excess(*profile(Cm, Em, cc, ~isn))[1] for cc in ctrl]); zc = zc[np.isfinite(zc)]
        print(f'{s}     {nm:8s}  {fr:+6.3f}   {zr:6.2f}      {zc.mean():+5.2f} {zc.std():4.2f}      {np.mean(zc >= zr):.3f}')
        ax = axs[side, col]; r = c / np.maximum(e, 1e-9)
        for cc in ctrl[:30]:
            c2, e2 = profile(Cm, Em, cc, ~isn); r2 = c2 / np.maximum(e2, 1e-9)
            ax.plot(bc, r2 / np.nanmedian(r2[(bc > 40) & (bc < 110)]), color='0.85', lw=0.6)
        nr = r / np.nanmedian(r[(bc > 40) & (bc < 110)])
        ax.errorbar(bc, nr, np.sqrt(np.maximum(c, 1)) / np.maximum(e, 1e-9) / np.nanmedian(r[(bc > 40) & (bc < 110)]),
                    fmt='o-', ms=3, lw=1, color='C3' if side == 0 else 'C0')
        ax.axvspan(66, 82, color='C1', alpha=0.12)
        ax.set_xlim(20, 140); ax.set_ylim(0.4, 2.0); ax.grid(alpha=.3)
        ax.set_title(f'step {s} ({STEPS[s]}), {nm}: z={zr:.1f}, control rank {np.mean(zc >= zr):.2f}', fontsize=8.5)
        if col == 0: ax.set_ylabel('rate / median (40–110°)')
        if side == 1: ax.set_xlabel('angle from ribbon centre (219.2°, 39.9°)')
fig.suptitle('IBEX-Lo H, 2009–2015 nominal seasons: radial profile around the ribbon centre (grey: 30 control centres; shaded: ribbon band)', fontsize=10)
fig.savefig(sys.argv[2] + '_profiles.png', dpi=110)

# maps: steps 7+8 combined, ram and anti-ram, as rate divided by a per-latitude median (flattens large-scale trend)
fig, axs = plt.subplots(1, 2, figsize=(14, 4.2), constrained_layout=True)
th = np.rad2deg(np.arccos(np.clip(P @ unit(*CEN), -1, 1)))
for side, nm in ((0, 'ram'), (1, 'anti-ram')):
    Cm = C[side, 6] + C[side, 7]; Em = (E[side, 6] + E[side, 7]) if E.ndim == 4 else E[side]
    R = np.where(Em > 0, Cm / np.where(Em > 0, Em, 1), np.nan)
    from scipy.ndimage import uniform_filter
    Rs = np.where(Em > 0, R, 0); W = (Em > 0).astype(float)
    num = uniform_filter(np.pad(Rs, ((0, 0), (5, 5)), mode='wrap'), size=(5, 11))[:, 5:-5]
    den = uniform_filter(np.pad(W, ((0, 0), (5, 5)), mode='wrap'), size=(5, 11))[:, 5:-5]
    rel = R / np.where(den > 0, num / den, np.nan)
    disp = np.roll(rel[:, ::-1], 15, axis=1)           # IBEX convention: lon increases to the left, centred on 270
    lon_disp = np.roll(lon[::-1], 15)
    ax = axs[side]
    im = ax.imshow(np.where(isn, np.nan, disp) if False else disp, origin='lower', extent=[0, 360, -90, 90],
                   cmap='magma', vmin=0.5, vmax=1.6, aspect='auto')
    # ribbon circle
    a = np.linspace(0, 2 * np.pi, 400); cz = unit(*CEN); u = np.cross(cz, [0, 0, 1.0]); u /= np.linalg.norm(u); w = np.cross(cz, u)
    for rad, ls in ((74.5, '-'),):
        pts = np.cos(np.deg2rad(rad)) * cz + np.sin(np.deg2rad(rad)) * (np.cos(a)[:, None] * u + np.sin(a)[:, None] * w)
        pl = np.rad2deg(np.arctan2(pts[:, 1], pts[:, 0])) % 360; pb = np.rad2deg(np.arcsin(pts[:, 2]))
        x = (360 - pl + 90) % 360     # display x for this convention
        o = np.argsort(a); xx = x.copy(); xx[np.abs(np.diff(x, prepend=x[0])) > 180] = np.nan
        ax.plot(xx, pb, color='cyan', lw=0.8, ls=ls)
    ax.set_xticks([0, 90, 180, 270, 360]); ax.set_xticklabels(['90', '0', '270', '180', '90'])
    ax.set_xlabel('ecliptic longitude (deg)'); ax.set_ylabel('ecliptic latitude (deg)')
    ax.set_title(f'steps 7+8 (0.87+1.8 keV), {nm}: rate / local smooth (±15° lat, ±33° lon)', fontsize=9)
    fig.colorbar(im, ax=ax, shrink=0.85)
fig.savefig(sys.argv[2] + '_maps.png', dpi=110)
