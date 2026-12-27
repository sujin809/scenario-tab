#!/usr/bin/env bash
# Rebuild from the private, frozen output of the preceding study. No new API calls.
set -euo pipefail
cd "$(dirname "$0")"
root=$(cd ../../.. && pwd)
[[ "$MAIN_OUT" == /* && "$MAIN_OUT" != "$root"* && "$OUT" == /* && "$SRC" == /* && "$PRIOR" == /* && "$LLMROOT" == /* ]]
if [[ -d "$MAIN_OUT" && -n "$(ls -A "$MAIN_OUT")" ]]; then echo "Use a fresh MAIN_OUT directory" >&2; exit 1; fi
mkdir -p "$MAIN_OUT" results figures
export SRC PRIOR OUT MAIN_OUT LLMROOT
export REF="${REF:-$SRC}" KRFONT="${KRFONT:-$REF}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR="$MAIN_OUT/mpl" NUMBA_CACHE_DIR="$MAIN_OUT/numba"
export PYTHONPATH="$PWD:$PWD/../2026-12-27-verified:$PWD/../2026-12-27-open:$PWD/../2026-12-27-relations:$PWD/../2026-12-27-conditional-groups:$PWD/../2026-12-27-interaction:$PWD/../2026-12-27-three-tables:$root:$root/sjds_cluster:$root/sjds_dag:$PWD/../2026-12-27-credit/replay${SJDS_PACKAGES:+:$SJDS_PACKAGES}"
python prepare_rows.py
python project.py
"${REPORT_PYTHON:-python}" plot_main.py
python verify.py
