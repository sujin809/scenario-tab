#!/usr/bin/env bash
# All row-level inputs and diagnostics live outside the repository.
set -euo pipefail
cd "$(dirname "$0")"
root=$(cd ../../.. && pwd)
for key in LOW MAIN_OUT CACHE SRC OUT LLMROOT REF; do
    [[ ${!key} == /* && ${!key} != "$root"* ]] || { echo "Set $key to an absolute external path" >&2; exit 1; }
done
export LOW MAIN_OUT CACHE SRC OUT LLMROOT REF
mkdir -p "$CACHE"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export NUMBA_CACHE_DIR="$CACHE/numba" MPLCONFIGDIR="$CACHE/mpl" MPLBACKEND=Agg
export PYTHONPATH="$PWD:$PWD/../2026-12-27-three-tables:$root:$root/sjds_cluster:$root/sjds_dag:$PWD/../2026-12-27-credit/replay"
python splits.py
for name in Credit Adult Shoppers; do
    python diagnostic.py "$name"
    python diagnostic.py "${name}_attributes"
done
"${REPORT_PYTHON:-python}" render.py
"${REPORT_PYTHON:-python}" verify.py
