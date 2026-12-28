# Run from bash. Keep raw inputs and generated records outside the repository.
set -euo pipefail
umask 077
export PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export ARCH="$PROJECT/../2026-12-28-expansion" MASKS="$PROJECT/../2026-12-28-masked-umap"
: "${NEXT:?new private work folder}" "${FROZEN:?original expansion folder}" "${BENCHROOT:?benchmark data}"
[[ "$NEXT" == /* && "$NEXT" != "$FROZEN" && "$NEXT" != "$(cd "$PROJECT/../../.." && pwd)"* ]]
export RUN="$NEXT" CHECK="$NEXT/check"
source "$MASKS/env.sh"
cd "$PROJECT"
export PYTHONPATH="$PROJECT:$MASKS:$PYTHONPATH"
mkdir -p results figures plans "$NEXT"/{train,data,check,maps,log,profiles,bench}
