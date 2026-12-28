#!/usr/bin/env bash
# Recreate this study with the original trusted local caches. No API requests.
set -euo pipefail
umask 077
export LAB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${RUN:?new external work directory}" "${S:?locked edges study}" "${S0:?locked types study}"
: "${W:?common study}" "${LLMROOT:?SJDS data folder}"
[[ "$RUN" == /* && "$RUN" != "$(cd "$LAB/../../.." && pwd)"* ]]
[[ ! -e "$RUN" ]] || { echo "Choose a new work directory for this run." >&2; exit 1; }
mkdir -p "$RUN"
source "$LAB/../2026-12-28-edges/env.sh"
export RUN PYTHONPATH="$LAB:$EDGE/../2026-12-28-masked-type2a:$PYTHONPATH"
export MASKED_WORK="$RUN/a" VIEWS="$RUN/maps" FROZEN_B="$OUT" OUT="$RUN/b"
mkdir -p "$OUT" "$MASKED_WORK" "$VIEWS"
cd "$LAB"
bash benchmark.sh
python rerun_a.py
python rerun_b.py
python audit.py
python -m unittest test_verification
python release.py
python "$C/bench_folds.py"
python regions.py
python sensitivity.py
python utility.py
python summarize.py
python maps.py
python plot.py
python full_maps.py
python workbook.py
python verify.py
