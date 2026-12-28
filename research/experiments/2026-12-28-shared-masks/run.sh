#!/usr/bin/env bash
# Requires the completed observed-scenario run. Read the old fit points, never write to them.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$here/../2026-12-28-observed/env.sh"
cd "$here"
export SHARED_DIR="$NEXT/shared-masks"
mkdir -p "$SHARED_DIR" results figures
python project.py
python bounds.py
python check_hits.py
python draw.py
python verify.py
