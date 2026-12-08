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

## Update: 2009-2010 (94 orbits, 54,119 blocks, 21.6 M DEs), O histograms now aligned

Events (>= 30 min, >= 5 of 8 steps): 1159 total; P 258 (2009: 168, 2010: 89), N 510, A 391.
- O excess appears in all classes, concentrated at steps 1-3 (low energy), O/H excess ~0.09-0.14.
  H excess remains U-shaped (keV + 15-30 eV). Low-energy O fits surface sputtering.
- 184 of 257 P events are upstream (R > 25 RE). 82 of those are orbit-11-like
  (H excess dominated by steps 1-3): not a one-off.
- Orbit-11-like events cluster in spin-frame direction: ~270 deg in Oct-Dec 2009, ~110-125 deg
  in May-Jun 2010. The spin frame is roughly Sun-referenced, so a source fixed in that frame
  tracks Sun/Earth geometry rather than the sky. NB 270 deg overlaps the ISN-flow phase range.

## Moon check (scripts/moon.py, low-precision ephemeris, IBEX-centric)
Moon within 10 deg of Lo's scan circle: 10.8% of all blocks; P events 17%, A 17%, N 9%.
Clear lunar events (Moon in view AND event direction matches Moon's sector):
- o0052 2009-11-08, 31 h: Moon 2.3 deg from scan circle, sector 4; event dir 268 deg (sector 4)
- o0081 2010-06-17/18, ~15 h: Moon 1-8 deg, sector 1; event dir 78-90 deg (sector 1)
Most orbit-11-like events are NOT lunar: orbit 11 itself (Moon >= 40 deg away), the Oct 2009
cluster (o0050/o0051, 16-82 deg), May 2010 (o0079, ~67 deg), Dec 2009 (o0055, 57 deg).
The lunar events are useful as a known-source calibration of the method.

## Whole mission 2009-2019 (nominal 8-step arcs only; 188 special-mode arcs skipped)
Same event criteria. Particle-like upstream events per 100 h upstream: 1.2-1.3 (2009-2011),
1.5-2.2 (2012-2019). They did not disappear; raw counts fall late in the mission because fewer
arcs run in nominal mode. July 2012 change: quiet monitor rate drops ~25%, quiet golden
fraction rises 0.12 -> 0.15. Quiet H golden fraction declines steadily 0.53 -> 0.34; H during
particle-like events stays 0.67-0.77. See mission_2009_2019.png.

## Directions and durations of upstream particle-like events (R > 25 RE, 828 with directions)
- Duration: median 1.8 h (~450 spins, ~28 energy cycles); p90 16 h; max 55 h. (30 min minimum is a selection cut.)
- Directions sit ~90 deg from the Sun (scan circle), mostly within +-30 deg of the ecliptic, split
  between the two ecliptic points of the scan circle (sectors 1 and 4).
- Peak sector is the one pointing closest to Earth in 63% of events (chance 17%); within one sector
  in 92%. Typical angle from Earth 20-60 deg: Lo is looking past Earth at the near-Earth region
  (bow shock / magnetosheath / foreshock), not at Earth itself. Moon within 10 deg: 13 events.

## Line-of-sight geometry (GSE-like: X to Sun, Z ecliptic north). CORRECTS the note above.
Earth-sector events (521): IBEX on the night side (X<0) in 95%, IBEX X median -21 RE; LOS passes
the Sun-Earth line at ~17-29 RE and crosses the tail region (X<-10, rho<25) in 87%. Only 3% look
through the upstream/foreshock region. These are views ACROSS THE MAGNETOTAIL from the night-side
flanks, not of the bow shock/foreshock.
Non-Earth events (307): 74% look at high ecliptic latitude (|lat|>45); IBEX on night side in 70%;
LOS crosses the tail region in 53%, upstream region in 20%; closest approach to Earth 30-42 RE.
Candidates: tail lobes / plasma mantle / high-latitude magnetosheath; ~60 dayside events through
the upstream region. Still needed: baseline geometry from non-event times (selection effect).

## Event characteristics (828 particle-like events beyond 25 RE; event_character.png)
- Amplitude (peak/baseline - 1): power-law tail, MLE index ~1.97 above A~1; durations index ~1.71.
- Profiles roughly symmetric (median rise 0.8 h, decay 0.6 h); dayside events rise faster (0.4 h).
- H excess U-shaped in energy; high-latitude group hardest (35% of H excess at 1.8 keV),
  tail and dayside groups softer. O excess concentrated at low energy in all groups, O/H ~0.03.
- Coincidence quality: event H golden fraction 0.63-0.70; event O only 0.25-0.34 (below quiet-time
  O, ~0.43 in 2009-10) -> much of the "O" excess is double-coincidence events, possibly not real O.

## "Other" events (83): two recurring families (other_events.png)
A) Apr-May 2016/2017, consecutive arcs (o0323a-o0328a, o0364a-o0368a): IBEX at GSE ~(-20..-35, -12..-22, +14..+17),
   night-side dawn flank, north of ecliptic; 27-37 h; up to 13x baseline. H (low and high energy) jumps ~100x
   abruptly and stays up for ~2 days; golden excess at 60-180 deg spin angle plus brief all-sector spikes.
B) Oct-Dec most years (o0054/55, o0191b, o0269b, o0307b, o0348b, o0384b-o0387b, o0426b/427b): IBEX near the
   dusk terminator, GSE ~(-5..0, +23..+43, small), looking 10-20 deg past Earth (LOS within 5-10 RE of Earth).
Caution: the abrupt, step-like onsets suggest IBEX itself crossing into/out of a boundary region (magnetosheath /
tail flank / boundary layer), i.e. a LOCAL environment, not remote ENAs. R > 25 RE does not guarantee IBEX is in
the solar wind on the flanks. Needed: magnetopause + bow shock model to classify IBEX's own location.

## With OMNI (5-min, 2008-2019): IBEX location per block (Shue 1998 magnetopause; Slavin & Holzer bow
## shock scaled to OMNI nose distance; 4 deg aberration)
Time: solar wind 55%, magnetosheath 21%, magnetosphere 24%.
Share of blocks inside particle-like (P) events: magnetosheath 38%, magnetosphere 9%, solar wind 2.4%.
P events by majority location: sheath 785, magnetosphere 164, solar wind 206. Noise-like (N) events
are mostly inside the magnetosphere (1284 of 2158).
=> Most "particle-like events" are IBEX inside the magnetosheath (local plasma), not remote ENAs.
Solar-wind P events (188 with >= 80% of blocks in SW; orbit 11 is one, at GSE (34, 26, 0)):
- Near the model shock (< 3 RE outside) P probability 10.8%: likely shock crossings/model error.
- More than 10 RE upstream: steady floor of 1.7-1.9% of blocks. About half the SW events are here.
- NOT tied to foreshock connection: connected-to-shock blocks 2.2% vs unconnected 2.7%.
- Prefer quasi-perpendicular IMF: P probability rises from 1.0% (cone < 20 deg) to 3.2% (cone > 60 deg).
- Orbit 11: OMNI gap during state S1; IMF By ~ +8 nT, cone 60-90 deg during S2/S3; no clean match
  between direction jumps and IMF rotations at hourly resolution.

## Agent for far-upstream events (117 P events, >= 80% SW and > 10 RE beyond model shock)
Superposed epoch vs 3000 random quiet upstream times (upstream_epoch.png): at onset the solar wind is
compressed: pressure 3.6 vs 1.4 nPa, density 10.6 vs 4.6 cm^-3, |B| 8.6 vs 4.1 nT, more IMF rotation
(28 vs 20 deg / 30 min), lower Mach number; T and V rise after onset; AE elevated, SYM-H dips after.
Looks like stream-interaction (SIR/CIR) compressions or ICME sheaths.
Event probability vs solar-wind flux nV rises ~1000x: 0.02% (< 1e8 cm^-2 s^-1) to 25% (> 8e8)
(upstream_flux.png); similar for pressure, density, |B|; weak in speed.
=> Lo responds steeply to local ion flux; the magnetosheath events (dense, hot, deflected solar wind)
are plausibly the same response, which would explain their similar characteristics.

## Pickup-ion test (perpB.py): is the event direction perpendicular to the IMF?
Pickup ions move in the plane perpendicular to B, so a pickup-ion source should put the excess in the sector whose
look direction is most perpendicular to B. Far-upstream events (1519 blocks, 5-min OMNI B at each block):
peak sector median 56 deg from B vs 57 deg for other sectors; peak = most-perpendicular sector in 16% (chance 17%).
=> No sign of B-organized directions. The simple pickup-ion cycloid picture is not supported (caveats: OMNI B is
propagated from L1, sectors are 60 deg wide).

## Spacecraft-frame test (scframe.py): solar-wind flow direction vs spin axis
Spin axis per block from the normal of Lo's scan circle; flow direction from OMNI V (GSE).
Far-upstream event blocks (1519): the peak sector is the sector toward which the flow's off-axis component
points in 43% of blocks (chance 17%), same or adjacent sector 79% (chance 50%).
Event probability rises with the tilt alpha of the flow from the spin axis at FIXED flux, e.g. flux 2-4e8:
0.6% (alpha < 3 deg) -> 6.1% (alpha > 10 deg); flux > 4e8: 3.8% -> 38%.
=> Far-upstream events are solar-wind ions reaching Lo (most likely scattering/neutralizing off spacecraft or
collimator surfaces on the side facing the off-axis flow), controlled by flux x flow tilt: an instrumental
background. Magnetosheath flow is strongly deflected off-axis, which would explain why sheath events look alike.

## Does the flux x tilt background leak into quiet-time data? (the data that maps are built from)
Quiet far-upstream blocks (49,420; not in events, total rate < 1.1x orbit baseline). Golden-triple H rate does NOT
rise with solar-wind flux (steps 1-3: 44 -> 32 e-3/s from lowest to highest flux; steps 7-8: 23 -> 12) and shows no
consistent trend with flow tilt. => A quiet-interval selection like the team's appears to remove this background;
no leakage seen at this level. (The slight decrease with flux is unexplained; possibly a selection effect.)

## Background model and residuals (fit.py, residual.py)
Gradient-boosted classifier for "block is in a particle-like event" from: IBEX region, bow-shock margin, r/r_mp,
log solar-wind flux, flow tilt, log Pdyn, |B|, date. 5-fold cross-validation by arc: AUC 0.91, well calibrated.
Most important: bow-shock margin, date (instrument/operations), r/r_mp.
Of 1155 P events, 84 (>= 1 h) have mean model probability < 5% ("unexplained"): 37 solar wind, 35 magnetosphere,
12 sheath. Solar-wind residuals mostly still peak in the flow-tilt sector (19 same, 14 adjacent of 37) = same
mechanism at lower flux than modelled. Exceptions show excess in ALL sectors with sharp onsets, e.g.
2014-01-07 20:08 (o0232a, X=+41 RE) and 2012-05-17 06:40 (o0166b): both coincide with major solar energetic
particle events (X1.2 flare 2014-01-07; GLE 71 on 2012-05-17) -> penetrating radiation. Magnetosphere residuals:
IBEX near perigee inside the magnetosphere (plasma sheet / inner tail), not covered by the model features.
Next: GOES >10 MeV protons (added to fetch_omni.py) to flag SEP periods.

## All-sector events = penetrating radiation signature (checked without GOES)
o0232a (2014-01-07, 90 blocks): monitor excess flat across energy steps (10-15% each step), flat across sectors
(16.2-17.2% each), classified-H excess ~4e-6 of monitor excess. o0166b (2012-05-17): flat across steps, broad in
sector (some extra in sectors 3-4), no H excess. Compare a typical flow-tilt event (o0389a): excess peaks at step 4
(31%) and is ~1% at steps 7-8, sector-concentrated. Energy-step independence means the particles bypass the ESA:
penetrating MeV protons. GOES confirmation pending.

## IBEX-Hi, 2009 (hi_analysis.py)
47 arcs, 38,832 blocks of ~692 s (48 spins), 6 steps. Hi events are mostly "noise-like" by the Q-ABC share,
so class labels do not carry over from Lo; tests below use all events.
- Event share of blocks: solar wind 9.9%, magnetosheath 33%, magnetosphere 29% (sheath = known sunshade background).
- Far upstream (> 10 RE beyond shock): event share rises with flux (0.6% at < 1e8 to 17% at > 5e8) but shows
  NO consistent flow-tilt dependence, and the peak sector is not the flow-tilt sector (14% same, chance 17%).
  => Hi has a flux-related upstream background, but not Lo's tilt-organized scattering.
Ribbon check (quiet far-upstream blocks, steps 3-4, Q-ABC): ribbon contrast 1.61 (0.079 vs 0.049 /s).
Off-ribbon rate flat with flux (0.051 -> 0.046) and tilt; contrast 1.48-1.90 with no trend in flux, 1.29-1.74 in
tilt (lowest at > 10 deg, small sample). => No sign that this background inflates ribbon fluxes in 2009 quiet data.

## Interstellar-flow peak in the Lo maps (scripts/maps/isn_fits.py)
Ram, quiet solar-wind blocks, 2009-2019; 2-D Gaussian + flat background on a 2-deg sampling grid around the peak
(ecliptic lon ~224, lat ~+4). Mission fits have chi2/dof 10-90, so uncertainties come from per-year fits.
H centres (per-year mean +- s.e.m.): step 1 223.2+-1.0, step 2 222.5+-1.1, step 3 223.8+-1.6, step 4 225.1+-1.1 deg lon;
lat +3.9..+4.2. Paired per-year differences (2009-2015): step 4 - step 2 = +2.6 +- 0.3 deg (positive every year, 1.9-4.1);
step 4 - step 1 = +2.0 +- 0.2 deg. Longitude width shrinks with step (13.7 -> 12.0 deg); step 4 - step 2 width = -1.2 +- 0.4,
larger in 2009-2011 (about -2.2) than 2012-2015 (about -0.4).
Reading: steps 1-2 include a broader component offset to lower longitude, plausibly interstellar H (strongest at solar
minimum); steps 3-4 are dominated by He sputtering products.
O: steps 1-3 track H (sputtered O); steps 5-7 show a weaker, narrower peak (lon width 6-7 deg, centres 217-229 +- 2-5)
consistent with direct interstellar O.

## Interstellar H through the cycle ("return of the son of interstellar H"), work in progress
CAUTION: reduce_lo.py scrambles 6-deg histogram bins for special-mode arcs (interleaved rows); nominal arcs are fine.
Special modes dominate the 2016-2019 interstellar seasons, so for those we use direct events (own RA/Dec).
Measure: per arc, H counts at the flow peak in steps 1 and 2 (exposure cancels: equal dwell); the step-1/step-2 ratio
rises steeply late in the season (Earth longitude ~165-178 deg) when interstellar H is present. Ratio relative to the
season's baseline (Earth lon 100-150):
- histograms: 2009 1.97+-0.27 (lon 174); 2010 5.22+-0.25 (175); 2011 1.95+-0.07 (168), 4.24+-0.23 (176);
  2013 1.04+-0.05 (172), 1.44+-0.16 (176); 2014 1.04+-0.05 (170), 1.22+-0.14 (174); 2015 0.97+-0.10 (170), 1.02+-0.14 (174)
- direct events: 2009 2.93+-0.07 (174); 2010 4.27+-0.14 (173); 2016 1.27+-0.06 (172)
The two methods differ in scale (different peak selection), so cross-method comparisons are only indicative.
2016 sits above 2013-2015 at similar longitude (tentative early return). Needed: direct-event results for 2013-2015
(same method) and 2017-2019.
Update with 2017A and 2018A direct events (isn_h_return.png): step-1/step-2 rise interpolated to Earth lon 170 deg
(log-linear fit to arcs at 158-176 deg, Poisson errors only): 2009 2.23+-0.03, 2010 2.68+-0.05, 2016 1.16+-0.03,
2017 1.86+-0.05, 2018 1.63+-0.04. Histogram-method values for 2013-2015 are ~1.0 at similar longitudes.
=> Interstellar H returns at 1 AU from 2016, reaching ~60-70% of the 2009-2010 rise by 2017-2018.
Still needed: 2019A (solar minimum) and direct-event baselines for 2013-2015; systematic errors from the 3-4 arcs per
season in the late window are not yet included.
2019 added: rise at 170 deg = 2.09 +- 0.04 (4 arcs), close to 2009 (2.23). Sequence: 2.23, 2.68 (2009-10) -> ~1.0 (2013-15,
histograms) -> 1.16 (2016) -> 1.86 (2017) -> 1.63 (2018) -> 2.09 (2019).
2013-2015 now from direct events too (isn_arcs_2013_2015.csv via isn_arc_extract.py): rise at 170 deg = 1.07+-0.02,
1.03+-0.02, 1.02+-0.04. Full same-method series: 2009 2.23, 2010 2.68, 2013 1.07, 2014 1.03, 2015 1.02, 2016 1.16,
2017 1.86, 2018 1.63, 2019 2.09 (Poisson errors 0.02-0.05). Interstellar H: present at minimum, gone 2013-2015, back by 2017-2019.
