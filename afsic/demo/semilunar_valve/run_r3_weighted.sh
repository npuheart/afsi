#!/usr/bin/env bash
# Experimental variant r3 (the AFSI run currently described in Section 4.7 of the submitted draft):
# FE-weighted transfer, incremental pressure, skew convection, midpoint coupling, fixed Brinkman wall.
# NOT the method of Section 3; kept only so the draft's numbers can be reproduced. 16 MPI ranks ~7 h.
# Usage: bash make_paper_mesh.sh; NP=16 bash run_r3_weighted.sh [out_dir]
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
np=${NP:-16}
out=${1:-data/r3_weighted_1p5s}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 AFSI_OFFLINE=1
export DT=0.0001 FIXED_BRINKMAN_WALL=1 IB_DIRECT_LOAD=1 FE_WEIGHTED_TRANSFER=1 SKEW_CONVECTION=1 CONVECTION_SCALE=1 INCREMENTAL_PRESSURE=1 COUPLING_MIDPOINT=1
export MESH_DIR=${MESH_DIR:-$PWD/data/mesh_paper} RESUME=${RESUME:-0} NX=16 NY=16 NZ=64 H=0.25 NATIVE_Q2_SNAPSHOTS=1
export P_AMPLITUDE_MMHG=2 T_END=${T_END:-1.5} STEPS=${STEPS:-15000} OUTPUT_EVERY=${OUTPUT_EVERY:-250} CHECKPOINT_EVERY=50 HISTORY_EVERY=${HISTORY_EVERY:-50}
export OUTPUT_PATH="$PWD/$out"
mkdir -p "$OUTPUT_PATH"
mpiexec -n "$np" python -u main.py 2>&1 | tee -a "$out.log"
