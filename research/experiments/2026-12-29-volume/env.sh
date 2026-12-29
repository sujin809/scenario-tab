set -euo pipefail
umask 077
study="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${VOLUME:?external folder for private draws and coordinates}"
[[ "$VOLUME" == /* && "$VOLUME" != "$(cd "$study/../../.." && pwd)"* ]]
source "$study/../2026-12-28-observed/env.sh"
cd "$study"
export VOLUME PYTHONPATH="$study:$PYTHONPATH"
mkdir -p "$VOLUME" figures results
