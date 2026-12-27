#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${R:?set R to your absolute scenario-tab repository root}"
: "${D:?set D to the absolute path to UCI default.xls}"
export F="${F:-$PWD/output}"
export PYTHONPATH="$R:$R/sjds_dag:$R/sjds_cluster${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=2 BLIS_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$PWD/cache" MPLCONFIGDIR="$PWD/cache/mpl" NUMBA_CACHE_DIR="$PWD/cache/num"
mkdir -p "$F" cache/{mpl,num} saved train hidden gen pools audit
python layout.py
python make_split.py
python tasks.py
python pairing.py
python validate.py
python neighbors.py
python generate.py
python sample_multi.py
python measure_coverage.py
python assess.py
python isolate.py
python summary.py
python check.py
python graphics.py
