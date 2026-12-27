#!/usr/bin/env bash
# Offline replay from existing training data, the unchanged controls, and saved GPT proposals.
set -euo pipefail
cd "$(dirname "$0")"
root=$(cd ../../.. && pwd)
old=$PWD/../2026-12-27-conditional-groups
[[ "$OUT" == /* && "$SRC" == /* && "$OUT" != "$SRC"* && "$OUT" != "$root"* && "$LLMROOT" == /* ]]
# The imported legacy prepare module reads REF on import. No old preparation is executed.
export REF="${REF:-$SRC}"
export OUT SRC LLMROOT OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD:$old:$PWD/../2026-12-27-interaction:$PWD/../2026-12-27-three-tables:$root:$root/sjds_cluster:$root/sjds_dag:$PWD/../2026-12-27-credit/replay${SJDS_PACKAGES:+:$SJDS_PACKAGES}"
export MPLBACKEND=Agg MPLCONFIGDIR="$OUT/mpl" NUMBA_CACHE_DIR="$OUT/numba"
report=${REPORT_PYTHON:-python}
mkdir -p "$OUT" figures results
cp "$old"/results/{benchmark,splits,stability}.csv results/
cp "$old"/figures/{Real_groups,Type1_UMAP}.png figures/
python proposal.py
python generate_groups.py
python evidence.py
python evaluate.py
python utility_eval.py
python summarize.py
python diagnostics.py
python delivery.py
python project.py
python mixing.py
"$report" charts.py
python examples.py
"$report" meeting_report.py
"$report" package_results.py
python verify.py
