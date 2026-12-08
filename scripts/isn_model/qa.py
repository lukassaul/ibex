"""Arc QA: per-arc amplitude/exposure at a reference flow vector; drop peak-region arcs (spin-axis lon >= 285)
whose amplitude is < 0.4x or > 2.5x the season median (special-mode arcs where step 2 / species differ).
Usage: python3 qa.py out.npy in1.npy [in2.npy ...]"""
import sys, numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from fitmodel import Season
from scipy.optimize import nnls
REF = (257.58, 4.93, 23.65, 6473.0)
arcs = [a for f in sys.argv[2:] for a in np.load(f, allow_pickle=True)]
keep = []
for s in sorted({a['season'] for a in arcs}):
    sa = [a for a in arcs if a['season'] == s]; S = Season(sa); m = S.model_unit(*REF)
    amp = {}
    for i, A in enumerate(S.arcs):
        k = S.arc_idx == i; M = np.column_stack([m[k], np.ones(k.sum())]); w = 1 / np.sqrt(np.maximum(S.c[k], 1))
        N, _ = nnls(M * w[:, None], S.c[k] * w); amp[A['arc']] = N[0] / A['E']
    axl = {a['arc']: np.rad2deg(np.arctan2(a['axis'][1], a['axis'][0])) % 360 for a in sa}
    pk = [amp[k] for k in amp if axl[k] >= 285]; med = np.median(pk)
    bad = [k for k in amp if axl[k] >= 285 and not (0.4 * med < amp[k] < 2.5 * med)]
    print(s, 'arcs', len(sa), 'in fit window', len(amp), 'dropped', bad)
    keep += [a for a in sa if a['arc'] in amp and a['arc'] not in bad]
np.save(sys.argv[1], keep, allow_pickle=True)
