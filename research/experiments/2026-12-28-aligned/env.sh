set -euo pipefail
export D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export C="$D/../2026-12-28-common" P="$D/../2026-12-28-partial" M="$D/../2026-12-28-specification"
: "${W:?previous experiment directory}" "${A:?fresh external directory}" "${LLMROOT:?LLMTab with sjds_v3}"
export PRIOR_W="$W"
export W="$A"
source "$C/env.sh"
cd "$D"
export PYTHONPATH="$D:$P:$M:$PYTHONPATH"
unset OPENROUTER_API_KEY
mkdir -p results figures
