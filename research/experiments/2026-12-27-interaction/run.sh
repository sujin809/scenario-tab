#!/usr/bin/env bash
# Replay a paired comparison with 2026-12-27-three-tables. No API or paid call.
set -euo pipefail
study=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$study/../../.." && pwd)
old="$study/../2026-12-27-three-tables"
[[ "$OUT" == /* && "$REF" == /* && "$OUT" != "$root"* && "$LLMROOT" == /* && "$REF" != "$OUT" ]]
export OUT REF LLMROOT
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR="$OUT/mpl" NUMBA_CACHE_DIR="$OUT/numba"
export PYTHONPATH="$study:$old:$root:$root/sjds_cluster:$root/sjds_dag:$root/research/experiments/2026-12-27-credit/replay"
mkdir -p "$OUT"
cd "$study"
python prepare.py
python hypotheses.py
python intervene.py
python evaluate.py
python aggregate.py
python target.py
python held_map.py
python utility.py
python aggregate.py utility
python "$old/projection.py"
python plots.py
python report.py
python workbook.py
python verify.py
