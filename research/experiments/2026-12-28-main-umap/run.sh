#!/usr/bin/env bash
# Use the original joint projection files and the exact same generated samples.
set -euo pipefail
cd "$(dirname "$0")"
root=$(cd ../../.. && pwd)
for key in LOW CACHE SRC OUT LLMROOT; do
    [[ ${!key} == /* && ${!key} != "$root"* ]] || { echo "Set $key to an absolute external path" >&2; exit 1; }
done
export LOW CACHE SRC OUT LLMROOT
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export MPLCONFIGDIR="$CACHE/mpl" MPLBACKEND=Agg
export PYTHONPATH="$PWD:$PWD/../2026-12-27-three-tables:$root:$root/sjds_cluster:$PWD/../2026-12-27-credit/replay"
python sensitivity.py
"${REPORT_PYTHON:-python}" main_figure.py
"${REPORT_PYTHON:-python}" viewer.py
"${REPORT_PYTHON:-python}" verify.py
