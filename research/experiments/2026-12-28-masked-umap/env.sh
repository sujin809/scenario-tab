# Source from a shell with the completed expansion and its local input caches.
set -euo pipefail
umask 077
export PLOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export LAB="$PLOT_DIR/../2026-12-28-expansion"
export PREV="$PLOT_DIR/../2026-12-28-verified-scenarios"
: "${CHECK:?private output directory}" "${RUN:?completed expansion directory}"
: "${PRIOR_RUN:?previous verification run}" "${S0:?types run}" "${S:?edges run}"
[[ "$CHECK" == /* && "$CHECK" != "$(cd "$PLOT_DIR/../../.." && pwd)"* ]]
source "$PLOT_DIR/../2026-12-28-edges/env.sh"
export PYTHONPATH="$LAB:$PREV:$EDGE/../2026-12-28-masked-type2a:$PYTHONPATH"
export MASKED_WORK="$PRIOR_RUN/a" VIEWS="$RUN/maps" FROZEN_B="$OUT" OUT="$RUN/data"
export CHECK RUN PRIOR_RUN
cd "$PLOT_DIR"
mkdir -p "$CHECK" figures results
