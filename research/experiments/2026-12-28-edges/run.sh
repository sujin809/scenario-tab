#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${S:?use a fresh external directory}" "${S0:?previous types experiment output}"
[[ ! -e "$S/output" && -d "$S0/input" && -d "$S0/output" ]]
source env.sh
python -m unittest test_kernel
python policy.py
python generate.py
python evaluate.py
python report.py
python maps.py
python verify.py
