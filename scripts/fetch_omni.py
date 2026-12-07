#!/usr/bin/env python3
"""Download 5-minute OMNI (solar wind at the bow-shock nose + AE/SYM-H indices) from NASA SPDF
and pack it into one file for the IBEX analysis. No account needed.

  python3 scripts/fetch_omni.py                 # 2008-2019 -> data/omni/omni5_2008_2019.npz
  python3 scripts/fetch_omni.py 2009 2010       # specific years

Columns kept (hroformat.txt numbering): IMF |B|, Bx, By/Bz GSE, By/Bz GSM; flow speed, Vx/Vy/Vz GSE;
density, temperature, flow pressure, E field, beta, Alfven Mach, magnetosonic Mach; bow-shock-nose
position (GSE); AE, AL, AU, SYM-H, ASY-H; GOES >10/>30/>60 MeV proton flux. Fill values (all-9 fields) become NaN.
Time is stored as IBEX MET (GPS seconds since 1980-01-06) so it lines up with the Lo blocks.
The packed file is a few tens of MB; the raw .asc files (~30 MB/yr) can be deleted afterwards.
"""
import datetime as dt, os, re, sys, time, urllib.request
import numpy as np

BASE = "https://spdf.gsfc.nasa.gov/pub/data/omni/high_res_omni/"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "data", "omni")
# 1-based column numbers from hroformat.txt -> names
COLS = {14: "B", 15: "Bx", 16: "By_gse", 17: "Bz_gse", 18: "By_gsm", 19: "Bz_gsm",
        22: "V", 23: "Vx", 24: "Vy", 25: "Vz", 26: "N", 27: "T", 28: "P", 29: "E",
        30: "beta", 31: "MA", 35: "bsn_x", 36: "bsn_y", 37: "bsn_z",
        38: "AE", 39: "AL", 40: "AU", 42: "SYMH", 44: "ASYH", 46: "Mms",
        47: "pflux10", 48: "pflux30", 49: "pflux60"}   # GOES proton flux >10, >30, >60 MeV (1/cm2/s/sr)
GPS0 = dt.datetime(1980, 1, 6)
LEAPS = [(dt.datetime(2006, 1, 1), 14), (dt.datetime(2009, 1, 1), 15), (dt.datetime(2012, 7, 1), 16),
         (dt.datetime(2015, 7, 1), 17), (dt.datetime(2017, 1, 1), 18)]   # GPS - UTC


def gps_minus_utc(d):
    off = 13
    for when, v in LEAPS:
        if d >= when:
            off = v
    return off


def retry(fn, tries=8, wait=10):
    for k in range(tries):
        try:
            return fn()
        except OSError as e:
            if k == tries - 1:
                raise
            d = min(wait * 2 ** k, 300)
            print(f"  network error ({e}); retry in {d}s", file=sys.stderr, flush=True)
            time.sleep(d)


def fetch(year):
    os.makedirs(OUT, exist_ok=True)
    local = os.path.join(OUT, f"omni_5min{year}.asc")
    if os.path.exists(local) and os.path.getsize(local) > 1e6:
        return local
    name = f"omni_5min{year}.asc"
    try:
        retry(lambda: urllib.request.urlopen(urllib.request.Request(BASE + name, method="HEAD"), timeout=60).close())
    except Exception:
        listing = retry(lambda: urllib.request.urlopen(BASE, timeout=60).read().decode("utf-8", "replace"))
        cands = sorted(set(re.findall(rf'href="([^"]*5min[^"]*{year}[^"]*\.asc)"', listing)))
        if not cands:
            sys.exit(f"no 5-min OMNI file for {year} found at {BASE}")
        name = cands[0]
    print(f"downloading {name}", flush=True)
    tmp = local + ".part"
    retry(lambda: urllib.request.urlretrieve(BASE + name, tmp))
    os.replace(tmp, local)
    return local


def is_fill(s):
    return re.fullmatch(r"-?9+\.?9*", s) is not None and len(s.replace("-", "").replace(".", "")) >= 2


def parse(path):
    met, data = [], {v: [] for v in COLS.values()}
    with open(path) as f:
        for line in f:
            w = line.split()
            if len(w) < 49:
                continue
            y, doy, hh, mm = int(w[0]), int(w[1]), int(w[2]), int(w[3])
            d = dt.datetime(y, 1, 1) + dt.timedelta(days=doy - 1, hours=hh, minutes=mm + 2.5)  # mid-interval
            met.append((d - GPS0).total_seconds() + gps_minus_utc(d))
            for c, name in COLS.items():
                s = w[c - 1]
                data[name].append(np.nan if is_fill(s) else float(s))
    return np.array(met), {k: np.array(v, np.float32) for k, v in data.items()}


def main():
    years = [int(a) for a in sys.argv[1:]] or list(range(2008, 2020))
    M, D = [], {v: [] for v in COLS.values()}
    for y in years:
        m, d = parse(fetch(y))
        M.append(m)
        for k in D:
            D[k].append(d[k])
        print(f"{y}: {len(m)} records, IMF coverage {np.isfinite(d['Bz_gsm']).mean():.0%}, "
              f"plasma coverage {np.isfinite(d['P']).mean():.0%}", flush=True)
    out = os.path.join(OUT, f"omni5_{years[0]}_{years[-1]}.npz")
    np.savez_compressed(out, met=np.concatenate(M), **{k: np.concatenate(v) for k, v in D.items()})
    print(f"wrote {out} ({os.path.getsize(out)/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
