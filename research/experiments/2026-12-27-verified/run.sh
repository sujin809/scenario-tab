#!/usr/bin/env bash
# Offline replay with immutable training partitions and saved hypotheses. No paid calls.
set -euo pipefail
cd "$(dirname "$0")"
root=$(cd ../../.. && pwd)
[[ "$PRIOR" == /* && "$OUT" != "$PRIOR"* && "$OUT" == /* && "$SRC" == /* && "$OUT" != "$SRC"* && "$OUT" != "$root"* && "$LLMROOT" == /* ]]
if [[ -d "$OUT" && -n "$(ls -A "$OUT")" ]]; then echo "Use a fresh OUT directory" >&2; exit 1; fi
mkdir -p "$OUT" figures results
export PRIOR REF="${REF:-$SRC}" SRC OUT LLMROOT
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR="$OUT/mpl" NUMBA_CACHE_DIR="$OUT/numba"
export PYTHONPATH="$PWD:$PWD/../2026-12-27-open:$PWD/../2026-12-27-relations:$PWD/../2026-12-27-conditional-groups:$PWD/../2026-12-27-interaction:$PWD/../2026-12-27-three-tables:$root:$root/sjds_cluster:$root/sjds_dag:$PWD/../2026-12-27-credit/replay${SJDS_PACKAGES:+:$SJDS_PACKAGES}"
report=${REPORT_PYTHON:-python}
here=$PWD
( cd "$LLMROOT/sjds_v3"; PYTHONPATH="$PWD:$root/sjds_dag:$here/../2026-12-27-three-tables:$here/../2026-12-27-open" python "$here/repeat_baseline.py" )
python hypotheses_first.py
python validate_train.py
python compile_rules.py
python generate_verified.py
python score.py
python tasks_verified.py
python maps.py
python audit.py
python detail.py
python narrative.py
python clean_export.py
"$report" plot.py
"$report" workbook.py
python verify.py
