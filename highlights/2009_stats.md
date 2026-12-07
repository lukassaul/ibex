# IBEX-Lo 2009: first statistical pass (orbits 11-58, no orbit 40)

Input: reduced files lo_2009A/B.npz -> 28,976 time-aligned 15-min blocks x 8 energy steps.
Scripts: scripts/analysis/cube.py, scripts/analysis/events.py

Event criteria: summed monitor rate > 1.5x orbit's 25th-percentile baseline, >= 5 of 8
energy steps up > 1.3x, >= 2 consecutive blocks. Classified by excess-weighted change in
golden-triple fraction: P (up > 0.02), N (down > 0.01), A (between).

| class | n | monitor-excess spectrum peak | direction concentration | where |
|---|---|---|---|---|
| P particle-like | 169 | flat, steps 3-4 | 0.53 (directional) | perigee pile-up 16-18 RE + spread |
| N noise-like | 232 | sharp, steps 4-5 | 0.21 (near isotropic) | mostly apogee 40-49 RE |
| A ambiguous | 221 | steps 4 | 0.57 | mostly apogee |

H direct events, coincidence mix (golden triple / double-D / other):
- quiet: 0.53 / 0.40 / 0.07
- P events: 0.71 / 0.26 / 0.03
- N events: 0.65 / 0.31 / 0.03

Classified-H excess vs step is U-shaped for all classes: strong at 1.8 keV (step 8) and at
15-30 eV (steps 1-2), minimum near 0.1-0.2 keV. P events carry the largest low-energy share.
Orbit 11's event (low-energy only) is atypical.
