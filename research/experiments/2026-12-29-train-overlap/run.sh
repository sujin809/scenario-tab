#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
if [[ -n "$(ls -A "$DIAG")" ]]; then
    echo 'Set DIAG to an empty private directory for a full replay.' >&2
    exit 1
fi
python layout.py
python density.py features fixed joint
python evaluate_rows.py
python summarize.py
python maps.py
python verify.py
