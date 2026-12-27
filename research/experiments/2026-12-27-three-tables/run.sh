#!/usr/bin/env bash
# Replay the saved responses without accessing any API.
set -euo pipefail
study=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$study/../../.." && pwd)
[[ "$OUT" == /* && "$LLMROOT" == /* && "$OUT" != "$root"* ]] || exit 1
mkdir -p "$OUT"
export OUT LLMROOT
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR="$OUT/mpl" NUMBA_CACHE_DIR="$OUT/numba"
export PYTHONPATH="$root:$root/sjds_cluster:$root/sjds_dag:$study:$root/research/experiments/2026-12-27-credit/replay"
cd "$study"
( cd "$LLMROOT/sjds_v3"
  PYTHONPATH="$PWD:$root/sjds_dag" python "$study/benchmark.py" shoppers adult default )
for name in Adult Credit Shoppers
do
    python tables.py "$name" 1227
    python tables.py "$name" 303
done
python scenarios.py
python generate.py
python recovery.py
python collect.py
python downstream.py
python collect.py utility
python matched.py
python projection.py
python plots.py
python report.py
python workbook.py
python verify.py
