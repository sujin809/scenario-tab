set -euo pipefail
umask 077
export STUDY="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${COH:?new private directory for this experiment}"
[[ "$COH" == /* && "$COH" != "$(cd "$STUDY/../../.." && pwd)"* && "$COH" != "$NEW" && "$COH" != "$DIAG" && "$COH" != "$NEXT" ]]
source "$STUDY/../2026-12-29-train-overlap/env.sh"
cd "$STUDY"
export COH PYTHONPATH="$STUDY:$PYTHONPATH"
mkdir -p figures results "$COH"
