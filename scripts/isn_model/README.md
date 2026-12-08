# ISN He forward model (rebuild of the 2009-era J-LISM approach in Python)

- `core.py`: analytic Kepler back-mapping of a local velocity to the incoming velocity at infinity, ionization survival
  exp(-beta0 r_E^2 * swept angle / h), drifting Maxwellian at infinity. Verified against numerical backward integration
  (agreement to 0.001 km/s).
- `instrument.py`: FOV sampling (triangular response, zero at 7 deg, for now) and look-cone rotation.
- `rate.py`: relative count rate for one boresight, integrating over FOV directions and speed.
- `test_season.py`: idealized season (IBEX at 1 AU with Earth's velocity, spin axis Sun-pointing). With the published
  flow vector (lon 255.7, lat 5.04, V 26.6 km/s, T 7350 K) the modelled peak is at Earth lon 132, look direction
  (222.0, +4.0); observed in our maps (224.4, +4.1).

- `instrument.he_response(esa, speed, pac_kv)`: relative in-flight He response, Swaczyna et al. 2023 (ApJS 266, 2),
  Table 1 / Eq. 9, PAC 16 kV (2009-2012) and 7 kV (2013-2020). Reproduces max 1 at E_ESA/E_atom ~0.35.
  Note: ESA 2 is NOT flat across the He speed range (0.98 at 60 km/s -> 0.75 at 80 km/s at 7 kV).

Next: real per-arc spin axes and bin look directions, per-bin exposure, Sokol et al. (2015) collimator transmission,
Swaczyna et al. (2023) relative energy response, single-season (2014) fit, then the joint season-shift fit with
injection-recovery error bars.
