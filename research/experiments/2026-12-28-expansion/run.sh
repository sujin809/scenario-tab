#!/usr/bin/env bash
# Run against the original local study caches. Nothing is sent to a model provider.
set -euo pipefail
umask 077
export LAB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PREV="$LAB/../2026-12-28-verified-scenarios"
: "${LLMROOT:?original SJDS data}" "${S0:?types directory}" "${S:?edges directory}"
: "${W:?common study directory}" "${PRIOR_RUN:?previous verification directory}" "${RUN:?fresh working directory}"
[[ "$RUN" == /* && "$RUN" != "$(cd "$LAB/../../.." && pwd)"* && ! -e "$RUN" ]]
[[ -d "$PRIOR_RUN/a" && -d "$PRIOR_RUN/b" ]]
source "$LAB/../2026-12-28-edges/env.sh"
export RUN PRIOR_RUN PYTHONPATH="$LAB:$PREV:$EDGE/../2026-12-28-masked-type2a:$PYTHONPATH"
export MASKED_WORK="$PRIOR_RUN/a" VIEWS="$RUN/maps" FROZEN_B="$OUT" OUT="$RUN/data"
mkdir -p "$OUT" "$VIEWS" "$LAB/figures" "$LAB/results"
cd "$LAB"
bash "$PREV/benchmark.sh"
python reconsider.py
python type1_draws.py
python benchmark_transfer.py
python expansion.py
python validate_draws.py
python reach.py
python low_only.py
python separation.py
python transfer.py
python transfer.py --inner
python embeddings.py
python plot.py
python summarize.py
python compare.py
python workbook.py
python verify.py
