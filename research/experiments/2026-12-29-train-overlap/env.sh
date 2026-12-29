set -euo pipefail
umask 077
overlap_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${DIAG:?private output folder for the spatial diagnostic}"
[[ "$DIAG" == /* && "$DIAG" != "$(cd "$overlap_dir/../../.." && pwd)"* && "$DIAG" != "$NEW" ]]
source "$overlap_dir/../2026-12-29-joint-mask/env.sh"
cd "$overlap_dir"
export DIAG PYTHONPATH="$overlap_dir:$PYTHONPATH"
mkdir -p results figures "$DIAG"
