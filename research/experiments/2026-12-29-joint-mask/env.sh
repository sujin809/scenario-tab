set -euo pipefail
umask 077
this_mask=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
: "${NEW:?absolute path outside repository for private mask run}"
[[ "$NEW" == /* && "$NEW" != "$(cd "$this_mask/../../.." && pwd)"* && "$NEW" != "$NEXT" ]]
export EXTEND="$NEW"
source "$this_mask/../2026-12-29-diverse/env.sh"
cd "$this_mask"
export REAL="$SRC" SHARED_DIR="$NEXT/shared-masks"
export PYTHONPATH="$this_mask:$PYTHONPATH:$this_mask/../2026-12-29-joint-regions"
mkdir -p results figures "$NEW"
