#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${R:?Set R to the scenario-tab repository root}"
: "${D:?Set D to UCI default.xls (absolute path)}"
export F="${F:-$PWD/reports}"
export PYTHONPATH="$R:$R/sjds_dag:$R/sjds_cluster${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=2 BLIS_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$PWD/cache" MPLCONFIGDIR="$PWD/cache/mpl" NUMBA_CACHE_DIR="$PWD/cache/num"
mkdir -p "$F" cache/{mpl,num} saved train hidden gen audit
python layout.py
python make_split.py
python tasks.py
python pairing.py
python validate.py
python generate.py
python utility.py
python followup.py
python limit_check.py
python verify.py
python report.py
