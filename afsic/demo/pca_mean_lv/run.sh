#!/usr/bin/env bash
# PCA-mean LV AFSI full cycle: T=1 s, dt=5e-5 (20000 steps), N=32 fluid, P2 solid.
# Usage: NP=56 ./run.sh [out_dir] [extra run_fsi.py args, e.g. --resume or --steps 10]
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
: "${CONDA_PREFIX:?activate the env from ../setup_env.sh first}"
np=${NP:-56}
out=${1:-full_cycle}
shift || true
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 XDG_CACHE_HOME="$PWD/jit-cache"
mpiexec -n "$np" -bind-to none python -u code/bind_mpi_rank.py code/run_fsi.py \
    --out "$out" --n 32 --dt .00005 --T 1 \
    --diagnostic-every 20 --checkpoint-every 200 --output-every 200 \
    --momentum-pc jacobi --correction-pc jacobi \
    --homogeneous-lifting-skip --cache-static-momentum --verify-cached-matrix \
    --fluid-output "$@" 2>&1 | tee -a "$out.log"
