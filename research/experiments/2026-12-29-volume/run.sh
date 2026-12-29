#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
python more.py
python evaluate_volume.py
python project.py
python diagnose.py
python volume_maps.py
python zoom.py
python verify.py
