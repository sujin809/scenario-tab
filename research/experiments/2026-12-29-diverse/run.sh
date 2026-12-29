#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
python diverse_prompts.py
python baseline.py
python projection_check.py
python explain_type1.py
python restore.py
python generate_diverse.py
python compare_diverse.py
python condition_audit.py
python maps_diverse.py joint
python maps_diverse.py cluster
python publish_figures.py
python verify_diverse.py
