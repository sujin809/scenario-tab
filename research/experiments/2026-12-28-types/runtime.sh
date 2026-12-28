set -euo pipefail
export B="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${S:?external work directory}"
export A="$S"
source "$S/env-types.sh"
export PYTHONPATH="$B/../2026-12-28-aligned:$PYTHONPATH"
