#!/usr/bin/env bash
set -euo pipefail
dir="$(cd "$(dirname "$0")" && pwd)"
source "$dir/../2026-12-28-common/env.sh"
cd "$dir"
python masks.py
python audit.py
python verify.py
