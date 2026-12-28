#!/usr/bin/env bash
# Reproduce all tables and figures on the Nezha dataset.
#
#   bash experiments/reproduce.sh /path/to/Nezha [cache_dir] [results_dir]
#
# The first argument is a checkout of https://github.com/IntelligentDDS/Nezha (about 3 GB).
set -euo pipefail

DATA=${1:?usage: reproduce.sh /path/to/Nezha [cache_dir] [results_dir]}
CACHE=${2:-cache/nezha}
OUT=${3:-results}
WORKERS=${WORKERS:-2}

evirca prepare --data "$DATA" --cache "$CACHE" --workers "$WORKERS"

# EviRCA, the re-implemented baselines, ablations, sensitivity, robustness and selective prediction
evirca experiments --cache "$CACHE" --out "$OUT"

# DC-Causal-RCA (requires the neural extra; about one hour on two CPU cores)
if python -c "import torch" 2>/dev/null; then
    evirca dc-causal --data "$DATA" --cache "$CACHE" --out "$OUT"
    evirca experiments --cache "$CACHE" --out "$OUT" --only main
fi

evirca figures --results "$OUT" --out "$OUT/figures" --cache "$CACHE" \
    --case OB_2022-08-22_043603 --case-services cartservice checkoutservice frontend
