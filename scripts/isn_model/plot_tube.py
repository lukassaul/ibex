"""Three-panel tube figure from slices.py output.
(a) 68%/95% regions in (V_inf, lambda_inf) per season; (b) across-tube offset lambda0(V) - reference tube, magnified;
(c) along-tube profile Delta chi^2_min(V). chi^2 rescaled per season by chi2_min/ndof.
Usage: python3 plot_tube.py slices_dir out.png"""
import sys, glob
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

MU = 1.32712440018e11; R0 = 1.495978707e8
def tube(V, lpk=222.0): return lpk + np.rad2deg(np.arcsin(MU / (MU + R0 * V**2)))

S = []
for f in sorted(glob.glob(sys.argv[1] + '/s*.npz')):
    z = dict(np.load(f)); z['season'] = int(z['season'])
    z['scale'] = z['chi2min'].min() / int(z['ndof'])
    z['dmin'] = (z['chi2min'] - z['chi2min'].min()) / z['scale']          # along-tube profile
    z['sig'] = np.sqrt(z['scale'] / np.maximum(z['curv'], 1e-9))           # across-tube 1-sigma in lambda
    # the physics is smooth in V; remove sampling jitter with low-order polynomials, evaluated on a fine grid
    Vf = np.linspace(z['V'].min(), z['V'].max(), 261)
    for k, deg in (('lam0', 4), ('sig', 3), ('dmin', 6)):
        z[k] = np.polyval(np.polyfit(z['V'], z[k], deg), Vf)
    z['dmin'] -= z['dmin'].min(); z['V'] = Vf
    S.append(z)
cmap = plt.get_cmap('viridis')
col = {z['season']: cmap(0.05 + 0.8 * (z['season'] - 2009) / 10) for z in S}

# reference tube: inverse-variance mean of lambda0 over seasons, at each V
Vg = S[0]['V']
for z in S: assert np.allclose(z['V'], Vg)
W = np.array([1 / z['sig']**2 for z in S]); L = np.array([z['lam0'] for z in S])
ref = np.sum(W * L, 0) / np.sum(W, 0)
refc = np.polyval(np.polyfit(Vg, ref, 3), Vg)

fig = plt.figure(figsize=(8.2, 10.5), constrained_layout=True)
gs = fig.add_gridspec(3, 1, height_ratios=[2.3, 1.5, 1.0])
ax, bx, cx = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])

# (a) regions
lam = np.linspace(244, 266, 900)
for lpk in (220, 222, 224):
    ax.plot(Vg, tube(Vg, lpk), color='0.82', lw=0.8, zorder=0)
    if lpk != 220:
        ax.text(31.6, tube(31.6, lpk) + 0.25, r'$\lambda_{\rm pk}=' + str(lpk) + r'^\circ$', fontsize=7, color='0.5', rotation=-24)
for z in S:
    c = col[z['season']]
    D = z['dmin'][None, :] + ((lam[:, None] - z['lam0'][None, :]) / z['sig'][None, :]) ** 2
    ls = '--' if z['season'] >= 2016 else '-'
    ax.contourf(Vg, lam, D, levels=[0, 2.30], colors=[c], alpha=0.22)
    ax.contour(Vg, lam, D, levels=[2.30], colors=[c], linewidths=1.3, linestyles=ls)
pub = [('Swaczyna+ 2023 (IBEX)', 26.6, 255.7, '*', 11, (8, 6)), ('McComas+ 2015 (IBEX)', 25.4, 255.7, 's', 6, (-14, 9)),
       ('Bzowski+ 2012 (IBEX)', 23.2, 259.0, '^', 7, (8, 2)), ('Witte 2004 (Ulysses)', 26.3, 255.4, 'D', 6, (8, -12))]
for lab, v, l, m, ms, xy in pub:
    ax.plot(v, l, m, color='k', ms=ms, mfc='white', mew=1.1, zorder=5)
    ax.annotate(lab, (v, l), xytext=xy, textcoords='offset points', fontsize=7.5, ha='right' if xy[0] < 0 else 'left')
ax.set_xlim(20, 33); ax.set_ylim(246.5, 262.5); ax.grid(alpha=.25)
ax.set_ylabel(r'inflow longitude $\lambda_\infty$ (deg)')
ax.set_title('(a) per-season 68% regions ($\\beta_\\infty$, $T$ profiled); dashed outline = direct-event seasons', fontsize=9.5, loc='left')
ax.tick_params(labelbottom=False)

# (b) across-tube offsets, magnified
for z in S:
    c = col[z['season']]; ok = z['dmin'] < 6.18
    off = z['lam0'] - refc
    bx.plot(Vg, off, color=c, lw=0.8, alpha=0.35)
    bx.fill_between(Vg, off - z['sig'], off + z['sig'], where=ok, color=c, alpha=0.25, lw=0)
    bx.plot(np.where(ok, Vg, np.nan), np.where(ok, off, np.nan), color=c, lw=2, ls='--' if z['season'] >= 2016 else '-')
    j = np.where(ok)[0]; j = j[-1] if len(j) else len(Vg) - 1
    bx.annotate(str(z['season']), (Vg[j], off[j]), xytext=(4, 0), textcoords='offset points', fontsize=7.5,
                va='center', color='0.2')
bx.axhline(0, color='0.5', lw=0.8)
bx.annotate('', xy=(20.8, 0.95), xytext=(20.8, -0.95), arrowprops=dict(arrowstyle='<->', color='k', lw=1.2))
bx.text(21.05, 0, 'Frisch+ 2013\n0.19°/yr\nover 2009–19', fontsize=7.5, va='center')
bx.set_xlim(20, 33); bx.set_ylim(-1.6, 1.6); bx.grid(alpha=.25)
bx.set_ylabel(r'$\lambda_0(V) - \lambda_{\rm ref}(V)$ (deg)')
bx.set_title('(b) across-tube offset of each season from the mean tube (±1σ; bold where Δχ²$_{\\min}$ < 6.18)', fontsize=9.5, loc='left')
bx.tick_params(labelbottom=False)

# (c) along-tube profile
for z in S:
    cx.plot(Vg, z['dmin'], color=col[z['season']], lw=1.6, ls='--' if z['season'] >= 2016 else '-')
cx.axhline(2.30, color='0.6', lw=0.7, ls=':'); cx.axhline(6.18, color='0.6', lw=0.7, ls='--')
cx.set_xlim(20, 33); cx.set_ylim(0, 25); cx.grid(alpha=.25)
cx.set_xlabel(r'inflow speed $V_\infty$ (km/s)'); cx.set_ylabel(r'$\Delta\chi^2_{\min}(V)$ (scaled)')
cx.set_title('(c) along-tube profile: where on the tube each season prefers to sit', fontsize=9.5, loc='left')
ax.legend(handles=[Line2D([], [], color=col[z['season']], lw=2, ls='--' if z['season'] >= 2016 else '-',
                           label=str(z['season']) + (' (DE)' if z['season'] >= 2016 else '')) for z in S],
          ncol=2, fontsize=7.5, loc='upper right', frameon=False, title='season', title_fontsize=8)
fig.suptitle('IBEX-Lo interstellar He: the degeneracy tube, season by season', fontsize=11.5)
fig.savefig(sys.argv[2], dpi=130)
for z in S:
    i = np.argmin(z['dmin']); print(z['season'], f"V*={Vg[i]:.1f} lam*={z['lam0'][i]:.2f} sig={z['sig'][i]:.2f} scale={z['scale']:.2f} narcs={int(z['narcs'])}")
