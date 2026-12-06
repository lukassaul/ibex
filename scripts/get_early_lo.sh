#!/usr/bin/env bash
# Download IBEX-Lo raw data (events, histograms, attitude, state, star sensor)
# for the early mission: 2009A-2010B, orbits 11-106. Run from the repo root.
# Resumable: re-running skips files already complete.
#
#   bash scripts/get_early_lo.sh            # 2009A 2009B 2010A 2010B
#   bash scripts/get_early_lo.sh 2009A      # just one half-year
set -euo pipefail
cd "$(dirname "$0")/.."
YEARS=("${@:-2009A 2009B 2010A 2010B}")
[ $# -eq 0 ] && YEARS=(2009A 2009B 2010A 2010B)
echo "Half-years: ${YEARS[*]}"
python3 scripts/ibex_fetch.py raw-get --lo --years "${YEARS[@]}" --dry-run > /dev/null
read -r -p "Proceed with download into data/raw? [y/N] " ok
[[ "$ok" =~ ^[Yy]$ ]] || exit 0
python3 scripts/ibex_fetch.py raw-get --lo --years "${YEARS[@]}" --dest data/raw
echo "Done. Files under data/raw/Raw_Data_Release_1/"
