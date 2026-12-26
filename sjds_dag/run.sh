#!/usr/bin/env bash
set -eu
export PYTHONPATH="$PWD"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=2
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-/tmp/sjds_cache}"
p=$(dirname "$0")
python "$p/synthesis.py" "$1" "$2"
python "$p/embed.py" "$1" "$2"
