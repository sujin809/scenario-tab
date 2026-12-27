#!/usr/bin/env bash
# Offline replay using the stored 15 aggregate-only responses.
set -euo pipefail
study=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$study/../../.." && pwd)
old="$study/../2026-12-27-three-tables"
last="$study/../2026-12-27-interaction"
[[ "$OUT" == /* && "$OUT" != "$root"* && "$REF" == /* && "$PRIOR" == /* && "$LLMROOT" == /* ]]
[[ "$OUT" != "$REF" && "$OUT" != "$PRIOR" ]]
export OUT REF PRIOR LLMROOT
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR="$OUT/mpl" NUMBA_CACHE_DIR="$OUT/numba"
export PYTHONPATH="$study:$last:$old:$root:$root/sjds_cluster:$root/sjds_dag:$root/research/experiments/2026-12-27-credit/replay${SJDS_PACKAGES:+:$SJDS_PACKAGES}"
report_python=${REPORT_PYTHON:-python}
python -c "import numpy, pandas, xgboost, umap, sklearn"
"$report_python" -c "import fitz, openpyxl, xlsxwriter, fontTools, matplotlib, pandas"
mkdir -p "$OUT"
cd "$study"
python prepare.py
python propose.py
python pool.py
python controls.py
python conditional.py
python reconstruction.py
python reach.py
python embed_all.py
python separation.py
python tasks_eval.py
python aggregate.py
python collisions.py
python export_clean.py
python sensitivity.py
"$report_python" maps.py
"$report_python" workbook.py
"$report_python" report.py
python verify.py
