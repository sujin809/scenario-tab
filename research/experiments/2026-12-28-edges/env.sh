set -euo pipefail
export EDGE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export B="$EDGE/../2026-12-28-types"
: "${S0:?completed types experiment directory}" "${S:?fresh edges directory}"
[[ "$S0" != "$S" && "$S" == /* ]]
export A="$S"
source "$EDGE/../2026-12-28-aligned/env.sh"
export SRC="$S0/input" REF="$S0/input" PYTHONPATH="$EDGE:$B:$PYTHONPATH"
cd "$EDGE"
mkdir -p results figures
