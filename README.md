# IBEX-Lo time-series analysis

Working repo for a close look at IBEX-Lo neutral atom data, with a focus on
event-level time series. Raw data stays local (see `.gitignore`); this repo
holds code and highlights.

## Getting data (public, no account needed)

```bash
python3 -m pip install remotezip
python3 scripts/ibex_fetch.py raw-list > raw_contents.txt   # index of the 32 GB raw release, no full download
python3 scripts/ibex_fetch.py raw-get --include '*lode*' '*lohb*' --orbits 11-60 --dry-run
python3 scripts/ibex_fetch.py mirror release17 --dest data    # IBEX-Lo full-cycle maps
```

Source: NASA SPDF, https://spdf.gsfc.nasa.gov/pub/data/ibex/
