#!/usr/bin/env bash
# Offline replay with immutable training partitions and saved hypotheses. No paid calls.
set -euo pipefail
cd "$(dirname "$0")"
root=$(cd ../../.. && pwd)
[[ "$OUT" == /* && "$SRC" == /* && "$OUT" != "$SRC"* && "$OUT" != "$root"* && "$LLMROOT" == /* ]]
if [[ -d "$OUT" && -n "$(ls -A "$OUT")" ]]; then echo "Use a fresh OUT directory" >&2; exit 1; fi
mkdir -p "$OUT" figures results
export REF="${REF:-$SRC}" SRC OUT LLMROOT
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR="$OUT/mpl" NUMBA_CACHE_DIR="$OUT/numba"
export PYTHONPATH="$PWD:$PWD/../2026-12-27-relations:$PWD/../2026-12-27-conditional-groups:$PWD/../2026-12-27-interaction:$PWD/../2026-12-27-three-tables:$root:$root/sjds_cluster:$root/sjds_dag:$PWD/../2026-12-27-credit/replay${SJDS_PACKAGES:+:$SJDS_PACKAGES}"
report=${REPORT_PYTHON:-python}
here=$PWD
( cd "$LLMROOT/sjds_v3"; PYTHONPATH="$PWD:$root/sjds_dag:$here/../2026-12-27-three-tables" python "$here/baseline.py" )
cp ../2026-12-27-relations/results/{splits,stability}.csv results/
python fixed_map.py fit
python open_plans.py
python build.py
python singles.py
python score.py
python tasks_open.py
python audit_open.py
python shoppers_detail.py
python fixed_map.py transform
python clean_export.py
"$report" plot.py
"$report" workbook.py
python verify_open.py
