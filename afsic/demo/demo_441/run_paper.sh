#!/usr/bin/env bash
# Section 4.4 (Cook's membrane): the three rows of the paper table, beta = 1250 dyn/cm^3, dual spreading.
# Output: <out>/metrics_{M8,M16,M8_halfdt}.csv and snapshot_*.npz (about 2, 10 and 4 min serial).
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
out=${1:-$PWD/results}; mkdir -p "$out"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 AFSI_OFFLINE=1
M=8  BETA_MULT=10                  OUTPUT_PATH="$out" TAG=M8        python main.py > "$out/M8.log" 2>&1 &
M=16 BETA_MULT=10                  OUTPUT_PATH="$out" TAG=M16       python main.py > "$out/M16.log" 2>&1 &
M=8  BETA_MULT=5 DT_FACTOR=0.0005  OUTPUT_PATH="$out" TAG=M8_halfdt python main.py > "$out/M8_halfdt.log" 2>&1 &
wait
tail -n 1 "$out"/metrics_*.csv
