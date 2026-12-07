# IBEX-Lo time-series analysis

Working repo for a close look at IBEX-Lo neutral atom data, with a focus on
event-level time series. Raw data stays local (see `.gitignore`); this repo
holds code and highlights.

## Getting data (public, no account needed)

```bash
bash scripts/get_early_lo.sh                                   # 2009-2010 Lo raw data -> data/raw/
python3 scripts/ibex_fetch.py raw-list > raw_contents.txt   # index of the 32 GB raw release, no full download
python3 scripts/ibex_fetch.py raw-get --lo --years 2009A --dry-run    # Lo + ancillary for one half-year
python3 scripts/ibex_fetch.py mirror release17 --dest data    # IBEX-Lo full-cycle maps
```

Source: NASA SPDF, https://spdf.gsfc.nasa.gov/pub/data/ibex/

## Workflow

Raw data stays on your machine; reduce it locally and share the small summaries.

```bash
bash scripts/get_early_lo.sh                         # download 2009-2010 Lo raw files
python3 scripts/reduce_lo.py 2009A 2009B             # -> data/reduced/lo_<half>.npz (~tens of MB each)
python3 scripts/find_events.py data/reduced/lo_*.npz > events.csv
```

Later years, download + reduce in one go (resumable, skips half-years already reduced):

```bash
python3 scripts/get_and_reduce.py --sample            # 2011A 2013A 2015A 2017A 2019A
python3 scripts/get_and_reduce.py --all --clean       # 2011A-2019B, delete raw after each
```

`find_events.py` flags blocks where the 60-deg monitor rate jumps and the
golden-triple fraction rises (particle-like rather than noise-like).
