#!/usr/bin/env bash
# Rebuild from the private, frozen output of the preceding study. No new API calls.
set -euo pipefail
cd "$(dirname "$0")"
root=$(cd ../../.. && pwd)
[[ "$LOW" == /* && "$LOW" != "$root"* && "$OUT" == /* && "$SRC" == /* && "$PRIOR" == /* && "$LLMROOT" == /* ]]
if [[ -d "$LOW" && -n "$(ls -A "$LOW")" ]]; then echo "Use a fresh LOW directory" >&2; exit 1; fi
mkdir -p "$LOW" results figures
export SRC PRIOR OUT LOW LLMROOT
export REF="${REF:-$SRC}" KRFONT="${KRFONT:-$REF}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR="$LOW/mpl" NUMBA_CACHE_DIR="$LOW/numba"
export PYTHONPATH="$PWD:$PWD/../2026-12-27-main-umap:$PWD/../2026-12-27-verified:$PWD/../2026-12-27-open:$PWD/../2026-12-27-relations:$PWD/../2026-12-27-conditional-groups:$PWD/../2026-12-27-interaction:$PWD/../2026-12-27-three-tables:$root:$root/sjds_cluster:$root/sjds_dag:$PWD/../2026-12-27-credit/replay${SJDS_PACKAGES:+:$SJDS_PACKAGES}"
export MAIN_OUT="$LOW"
python candidates.py
python projection.py
python select_rows.py
python score_coverage.py
python contribution.py
"${REPORT_PYTHON:-python}" figures_20k.py
"${REPORT_PYTHON:-python}" unweighted.py
python verify.py
