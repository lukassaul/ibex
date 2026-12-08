"""Per-season chi^2 blobs in (V_inf, lambda_inf) on the analytic tube skeleton.
Delta chi^2 is rescaled by chi2_min/ndof per season (error inflation); contours at 68% (2.30) and 95% (6.18).
Usage: python3 plot_blobs.py grids_dir out.png"""
import sys, glob
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

MU = 1.32712440018e11; R0 = 1.495978707e8
files = sorted(glob.glob(sys.argv[1] + '/g*.npz'))
fig, ax = plt.subplots(figsize=(8, 6), constrained_layout=True)
cmap = plt.get_cmap('viridis')
V = np.linspace(20, 31, 200)
for lpk in (220, 222, 224):
    ax.plot(V, lpk + np.rad2deg(np.arcsin(MU / (MU + R0 * V**2))), ':', color='0.7', lw=0.8)
    ax.text(30.9, lpk + np.rad2deg(np.arcsin(MU / (MU + R0 * 30.9**2))) + 0.15, f'λpk {lpk}°', fontsize=7, color='0.5', ha='right')
rows = []
for f in files:
    z = np.load(f); s = int(z['season']); scale = float(z['chi2min']) / int(z['ndof'])
    D = (z['chi2'] - float(z['chi2min'])) / scale
    c = cmap((s - 2009) / 10)
    ax.contour(z['vel'], z['lam'], D, levels=[2.30], colors=[c], linewidths=1.8)
    ax.contour(z['vel'], z['lam'], D, levels=[6.18], colors=[c], linewidths=0.8, linestyles='--')
    i, j = np.unravel_index(np.nanargmin(D), D.shape)
    ax.plot(z['vel'][j], z['lam'][i], 'o', color=c, ms=5)
    ax.annotate(str(s), (z['vel'][j], z['lam'][i]), xytext=(4, 3), textcoords='offset points', fontsize=8, color=c)
    rows.append((s, z['lam'][i], z['vel'][j], z['beta'][i, j], z['T'][i, j], scale, int(z['narcs'])))
for lab, v, l, m in [('Swaczyna+ 2023', 26.6, 255.7, '*'), ('Bzowski+ 2012', 23.2, 259.0, '^'), ('Witte 2004', 26.3, 255.4, 'D')]:
    ax.plot(v, l, m, color='k', ms=9, mfc='none'); ax.annotate(lab, (v, l), xytext=(5, -10), textcoords='offset points', fontsize=7)
ax.set_xlabel(r'inflow speed $V_\infty$ (km/s)'); ax.set_ylabel(r'inflow longitude $\lambda_\infty$ (deg)')
ax.set_title(r'IBEX-Lo ISN He: per-season $\chi^2$ blobs (68% solid, 95% dashed; $\beta,T$ profiled)', fontsize=10)
ax.set_xlim(21, 31); ax.set_ylim(250, 264); ax.grid(alpha=.3)
fig.savefig(sys.argv[2], dpi=120)
print('season  lam   V    beta    T   chi2/ndof  arcs')
for r in rows: print(f'{r[0]}  {r[1]:.1f}  {r[2]:.1f}  {r[3]:.2f}  {r[4]:.0f}  {r[5]:.2f}  {r[6]}')
