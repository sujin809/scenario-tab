#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
: "${R:?Set R to the absolute scenario-tab checkout path}"
: "${D:?Set D to the local UCI default.xls file}"
export F="${F:-$PWD/downloads}"
mkdir -p "$F"
export PYTHONPATH="$R:$R/sjds_dag:$R/sjds_cluster${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 BLIS_NUM_THREADS=1
export MPLCONFIGDIR="$PWD/cache/mpl" NUMBA_CACHE_DIR="$PWD/cache/num"
python prepare.py
python k_review.py
python generate.py
python evaluate.py
python compare.py
python check.py
python map.py
python figures.py
python tables.py
python deck.py
