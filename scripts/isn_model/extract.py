"""Build per-arc, per-spin-bin step-2 ISN He data for the forward-model fit.

Seasons 2009-2015 (nominal mode): 6-deg histograms (blk_H, esa 2), bin directions from blk_ra/dec or the lite file's
esa-1 rows. Seasons 2016-2019 (special modes scramble the histograms): direct events binned in spin angle.

Per arc we store: spin axis, 60 bin look directions, counts, exposure (good 922-s accumulations), mean IBEX
heliocentric position/velocity (km, km/s, ecliptic J2000), season.
Good time: blocks whose step-2 H rate in bins >50 deg from the ISN peak direction exceeds 3x the arc median are cut.
Usage: python3 extract.py out.npy file1.npz [file2.npz ...]
"""
import sys, datetime as dt
import numpy as np

EPS = np.deg2rad(23.4392911)
AU = 1.495978707e8
RE = 6371.0
ISN_LOOK = (224.0, 4.0)        # approximate ISN He peak look direction (ecliptic)
BLK = 922.3


def radec_to_ecl_vec(ra, dec):
    ra, dec = np.deg2rad(ra), np.deg2rad(dec)
    x = np.cos(dec) * np.cos(ra); y = np.cos(dec) * np.sin(ra); z = np.sin(dec)
    return np.stack([x, np.cos(EPS) * y + np.sin(EPS) * z, -np.sin(EPS) * y + np.cos(EPS) * z], -1)


def unit(l, b):
    l, b = np.deg2rad(l), np.deg2rad(b)
    return np.array([np.cos(b) * np.cos(l), np.cos(b) * np.sin(l), np.sin(b)])


def earth_state(met):
    """Heliocentric ecliptic position (km) and velocity (km/s) of Earth, low-precision solar ephemeris."""
    def pos(t):
        n = (2444244.5 + (t - 15) / 86400) - 2451545.0
        L = 280.460 + 0.9856474 * n; g = np.deg2rad(357.528 + 0.9856003 * n)
        lam = np.deg2rad((L + 1.915 * np.sin(g) + 0.020 * np.sin(2 * g)) % 360)
        R = 1.00014 - 0.01671 * np.cos(g) - 0.00014 * np.cos(2 * g)
        return -R * AU * np.array([np.cos(lam), np.sin(lam), 0 * lam])   # Earth = -Sun direction
    p = pos(met); v = (pos(met + 1800) - pos(met - 1800)) / 3600
    return p, v


def gse_to_ecl(vec_gse, met):
    pE, _ = earth_state(met)
    xs = -pE / np.linalg.norm(pE)                    # GSE x: Earth -> Sun
    ys = np.cross([0, 0, 1.0], xs)
    return vec_gse[0] * xs + vec_gse[1] * ys + vec_gse[2] * np.array([0, 0, 1.0])


def season(t):
    d = dt.datetime(1980, 1, 6) + dt.timedelta(seconds=float(t))
    return d.year if d.month <= 6 else d.year + 1


def spin_axis(dirs, met):
    w, V = np.linalg.eigh(dirs.T @ dirs)
    a = V[:, 0]
    pE, _ = earth_state(met)
    return a if np.dot(a, -pE) > 0 else -a           # roughly sun-pointing


def psi_frame(a):
    e1 = np.array([0, 0, 1.0]) - a[2] * a; e1 /= np.linalg.norm(e1); e2 = np.cross(a, e1)
    return e1, e2


def ibex_state(t, pos_re):
    """Mean heliocentric r, u for a set of block times and GSE positions (RE)."""
    order = np.argsort(t); t, pos_re = t[order], pos_re[order]
    rs, us = [], []
    vrel = np.gradient(pos_re * RE, t, axis=0) if len(t) > 2 else np.zeros_like(pos_re)
    vrel = np.where(np.abs(vrel) < 10, vrel, 0)      # drop gaps / jumps
    for ti, p, v in zip(t, pos_re, vrel):
        pE, vE = earth_state(ti)
        rs.append(pE + gse_to_ecl(p * RE, ti)); us.append(vE + gse_to_ecl(v, ti))
    return np.mean(rs, 0), np.mean(us, 0)


def good_blocks(counts, far):
    """counts (nblk,60), far (60,) bool -> bool mask of good blocks."""
    bg = counts[:, far].sum(1)
    med = max(np.median(bg), 1.0)
    return bg <= 3 * med + 3 * np.sqrt(med)


def arcs_from_hist(z, has_radec):
    out = []
    t, orb, esa, H, pos = z['blk_t'], z['blk_orbit'], z['blk_esa'], z['blk_H'], z['blk_pos']
    if has_radec:
        rra, rdec, rt, rorb = z['blk_ra'], z['blk_dec'], t, orb
    else:
        rra, rdec, rt, rorb = z['e1_ra'], z['e1_dec'], z['e1_t'], z['e1_orbit']
    isn = unit(*ISN_LOOK)
    for a in np.unique(orb):
        m = (orb == a) & (esa == 2)
        if m.sum() < 20: continue
        mr = rorb == a
        if mr.sum() == 0: continue
        dirs = radec_to_ecl_vec(rra[mr].astype(float), rdec[mr].astype(float))   # (n,60,3)
        tm = np.median(t[m])
        ax = spin_axis(dirs.reshape(-1, 3), tm)
        axlon = np.rad2deg(np.arctan2(ax[1], ax[0])) % 360
        if not (235 <= axlon <= 325): continue
        e1, e2 = psi_frame(ax)
        # per-block bin directions (the phase reference can jump within an arc): nearest direction row in time
        j = np.clip(np.searchsorted(rt[mr], t[m]), 0, mr.sum() - 1)
        db = dirs[j]                                                          # (nblk,60,3)
        psib = np.rad2deg(np.arctan2(db @ e2, db @ e1)) % 360
        Hm = H[m].astype(float); tb, pb = t[m], pos[m].astype(float)
        grp = np.round(psib[:, 0]).astype(int)            # phase-reference state of each block
        for gv in np.unique(grp):
            mg = grp == gv
            if mg.sum() < 10: continue
            psi = np.median(psib[mg], 0)
            bdir = np.cos(np.deg2rad(psi))[:, None] * e1 + np.sin(np.deg2rad(psi))[:, None] * e2
            far = np.rad2deg(np.arccos(np.clip(bdir @ isn, -1, 1))) > 50
            C = Hm[mg]; g = good_blocks(C, far)
            if g.sum() < 10: continue
            r, u = ibex_state(tb[mg][g], pb[mg][g])
            out.append(dict(arc=str(a) + ('' if mg.all() else f'_{gv}'), t=float(tm), season=season(tm), src='HB',
                            axis=ax, psi=psi, counts=C[g].sum(0), expo=float(g.sum()), nblk=int(mg.sum()), r=r, u=u))
    return out


def arcs_from_de(z):
    out = []
    t, orb, esa, pos = z['blk_t'], z['blk_orbit'], z['blk_esa'], z['blk_pos']
    met, sp, es, ra, de, dorb = z['de_met'], z['de_species'], z['de_esa'], z['de_ra'], z['de_dec'], z['de_orbit']
    isn = unit(*ISN_LOOK)
    for a in np.unique(dorb):
        md = dorb == a
        if md.sum() < 2000: continue
        d = radec_to_ecl_vec(ra[md].astype(float), de[md].astype(float))
        tm = np.median(met[md])
        ax = spin_axis(d[::5], tm)
        axlon = np.rad2deg(np.arctan2(ax[1], ax[0])) % 360
        if not (235 <= axlon <= 325): continue
        e1, e2 = psi_frame(ax)
        psi_ev = np.rad2deg(np.arctan2(d @ e2, d @ e1)) % 360
        k = (psi_ev // 6).astype(int) % 60
        psi = np.arange(60) * 6 + 3.0
        bdir = np.cos(np.deg2rad(psi))[:, None] * e1 + np.sin(np.deg2rad(psi))[:, None] * e2
        far = np.rad2deg(np.arccos(np.clip(bdir @ isn, -1, 1))) > 50
        mt, s2, h = met[md], es[md] == 2, sp[md] == 2
        ch = ((mt - mt.min()) // BLK).astype(int); nch = ch.max() + 1
        on = np.bincount(ch[s2], minlength=nch) > 0                         # step 2 sampled in this chunk
        C = np.zeros((nch, 60)); np.add.at(C, (ch[s2 & h], k[s2 & h]), 1)
        g = good_blocks(C, far) & on
        if g.sum() < 10: continue
        mb = (orb == a[:5]) | (orb == a)
        if mb.sum() < 3: mb = np.abs(t - tm) < 3 * 86400
        r, u = ibex_state(t[mb][::8], pos[mb][::8].astype(float))
        out.append(dict(arc=str(a), t=float(tm), season=season(tm), src='DE', axis=ax, psi=psi,
                        counts=C[g].sum(0), expo=float(g.sum()), nblk=int(on.sum()), r=r, u=u))
    return out


if __name__ == '__main__':
    outp, files = sys.argv[1], sys.argv[2:]
    allarcs = []
    for f in files:
        z = np.load(f)
        if 'de_met' in z.files and season(z['blk_t'][0]) >= 2016 or ('de_met' in z.files and '201' in f and int(f.split('lo_')[1][:4]) >= 2016):
            arcs = arcs_from_de(z)
        else:
            arcs = arcs_from_hist(z, 'blk_ra' in z.files)
        print(f, len(arcs), 'arcs', sorted({a['season'] for a in arcs}))
        allarcs += arcs
    np.save(outp, allarcs, allow_pickle=True)
