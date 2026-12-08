"""Blind scan: for every candidate centre on the sky, ribbon-band excess (66-82 deg vs sidebands), summed over
steps 5-7 and both ram/anti-ram orbit-normalised maps. Also scans the radius at the best centre.
Usage: python3 ribbon_scan.py maps_orbnorm.npz out.png"""
import sys, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.argv_ = sys.argv; sys.argv = [sys.argv[0], sys.argv[1], '/tmp/_r']
import importlib.util
src = open(__file__.rsplit('/', 1)[0] + '/ribbon.py').read().split('rng = np.random')[0]
exec(src)
# remove the common latitude profile left by per-orbit normalisation (each orbit is a meridian swath):
# divide every row by its median over longitude, per step and side. The tilted ribbon circle crosses many rows.
if '--nopole' in sys.argv_:
    isn = isn | (np.abs(LAT) > 60)     # every orbit crosses the ecliptic poles: heavily shared, normalisation-sensitive pixels
if '--latflat' in sys.argv_:
    for side in (0, 1):
        for k in range(8):
            R = np.where(E[side, k] > 0, C[side, k] / np.where(E[side, k] > 0, E[side, k], 1), np.nan)
            R[isn] = np.nan
            med = np.nanmedian(R, axis=1, keepdims=True)
            E[side, k] = E[side, k] * np.where(np.isfinite(med), med, 1)
def band_z(cen, rad=74.0, hw=8.0):
    tot_o = tot_p = 0.0
    for s in (5, 6, 7):
        for side in (0, 1):
            Cm, Em = C[side, s - 1], (E[side, s - 1] if E.ndim == 4 else E[side])
            th = np.rad2deg(np.arccos(np.clip(P @ unit(*cen), -1, 1))); ok = (~isn) & (Em > 0)
            on = ok & (np.abs(th - rad) < hw); sb = ok & (np.abs(th - rad) >= hw) & (np.abs(th - rad) < 3 * hw)
            if on.sum() < 5 or sb.sum() < 5: continue
            # sideband rate vs angle (linear) -> prediction in band
            x = th[sb]; y = Cm[sb] / Em[sb]; w = Em[sb]
            a, b = np.polyfit(x, y, 1, w=np.sqrt(w))
            tot_o += Cm[on].sum(); tot_p += ((a * th[on] + b) * Em[on]).sum()
    return (tot_o - tot_p) / np.sqrt(max(tot_p, 1)), tot_o / max(tot_p, 1) - 1
Lg = np.arange(0, 360, 6.0); Bg = np.arange(-84, 85, 6.0)
Z = np.array([[band_z((l, b))[0] for l in Lg] for b in Bg])
i, j = np.unravel_index(np.argmax(Z), Z.shape); best = (Lg[j], Bg[i])
LL, BB = np.meshgrid(Lg, Bg); dF = np.rad2deg(np.arccos(np.clip(unit(LL, BB) @ unit(219.2, 39.9), -1, 1)))
wA = np.cos(np.deg2rad(BB)) * (np.abs(BB) <= 60); near = dF < 20
zn = np.where(near, Z, -1e9).max(); kk = np.unravel_index(np.argmax(np.where(near, Z, -1e9)), Z.shape)
print('max z within 20 deg of Funsten centre', zn.round(1), 'at', (Lg[kk[1]], Bg[kk[0]]),
      '| area fraction of |lat|<=60 centres with z >= this', round((wA * (Z >= zn)).sum() / wA.sum(), 3),
      '| scan median/sd', np.median(Z[np.abs(BB) <= 60]).round(1), Z[np.abs(BB) <= 60].std().round(1))
np.savez(sys.argv_[2].replace('.png', '.npz'), Z=Z, Lg=Lg, Bg=Bg)
radii = np.arange(50, 100, 2.0); rz = [band_z(best, r)[0] for r in radii]; rzc = [band_z((219.2, 39.9), r)[0] for r in radii]
print('best centre', best, 'z', Z[i, j].round(1), 'excess', round(band_z(best)[1], 3), '| angle to Funsten centre',
      round(np.rad2deg(np.arccos(unit(*best) @ unit(219.2, 39.9))), 1), '| z at Funsten centre', round(band_z((219.2, 39.9))[0], 1))
print('best radius at best centre', radii[np.argmax(rz)], '; at Funsten centre', radii[np.argmax(rzc)])
fig, ax = plt.subplots(1, 2, figsize=(13, 4.3), constrained_layout=True, gridspec_kw=dict(width_ratios=[2, 1]))
im = ax[0].imshow(Z, origin='lower', extent=[0, 360, -87, 87], aspect='auto', cmap='viridis')
ax[0].plot(219.2, 39.9, 'r*', ms=14, mfc='none', mew=1.5, label='Funsten+ 2013 ribbon centre')
ax[0].plot(219.2 - 180, -39.9, 'rx', ms=9, label='antipode')
ax[0].plot(*best, 'wo', mfc='none', ms=10, label='scan maximum')
ax[0].set_xlabel('candidate centre ecliptic longitude (deg)'); ax[0].set_ylabel('candidate centre latitude (deg)')
ax[0].set_title('Blind scan: ribbon-band excess z (radius 74°, steps 5–7, ram+anti-ram)', fontsize=9.5); ax[0].legend(fontsize=7.5, loc='lower left')
fig.colorbar(im, ax=ax[0], label='z (stat. only)')
ax[1].plot(radii, rz, 'k-o', ms=3, label=f'scan maximum {best}'); ax[1].plot(radii, rzc, 'r-', label='Funsten centre')
ax[1].set_xlabel('assumed ribbon radius (deg)'); ax[1].set_ylabel('band excess z'); ax[1].grid(alpha=.3); ax[1].legend(fontsize=8)
ax[1].set_title('Radius scan', fontsize=9.5)
fig.savefig(sys.argv_[2], dpi=115)
