set -euo pipefail
umask 077
here_d="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${EXTEND:?private absolute path for new draws and projection cache}"
[[ "$EXTEND" == /* && "$EXTEND" != "$(cd "$here_d/../../.." && pwd)"* && "$EXTEND" != "$VOLUME" ]]
source "$here_d/../2026-12-29-volume/env.sh"
cd "$here_d"
export EXTEND PYTHONPATH="$here_d:$PYTHONPATH"
mkdir -p results figures proposals "$EXTEND"
