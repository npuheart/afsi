#!/usr/bin/env bash
# Sphere, eqs. 43-44 (isochoric neo-Hookean + log-J stabilisation), T=10 at dt=1e-3.
# Usage: NP=48 ./launch.sh [out_dir] [checkpoint_dir_to_restart_from]
# A restart needs the same NP as the run that wrote the checkpoint.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
: "${CONDA_PREFIX:?activate the env from ../setup_env.sh first}"
np=${NP:-48}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export DT=${DT:-.001} STEPS=${STEPS:-10000} CHECKPOINT_EVERY=${CHECKPOINT_EVERY:-100}
export OUTPUT_PATH="$PWD/${1:-full_T10}"
unset RESTART_FROM
if [ "$#" -ge 2 ]; then
    export RESTART_FROM="$2"
fi
if [ -e "$OUTPUT_PATH" ]; then
    echo "Output path already exists: $OUTPUT_PATH" >&2
    exit 2
fi
set +e
mpiexec -n "$np" -bind-to hwthread python -u run_eq44.py > "${OUTPUT_PATH}.log" 2>&1
status=$?
printf '%s\n' "$status" > "${OUTPUT_PATH}_exit_code.txt"
exit "$status"
