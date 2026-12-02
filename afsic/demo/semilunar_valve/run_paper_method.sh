#!/usr/bin/env bash
# Aortic valve (paper Section 4.7) with only the method of the paper (Section 3).
#   coupling : unweighted four-point-kernel interpolation + dual spreading (IB_DIRECT_LOAD=1, FE_WEIGHTED_TRANSFER=0)
#   fluid    : Algorithm 1, non-incremental Chorin projection, backward Euler, explicit convection
#              (INCREMENTAL_PRESSURE=0, SKEW_CONVECTION=0, CONVECTION_SCALE=1); grad-div gamma = 0
#   structure: explicit position update with the end-of-step velocity (COUPLING_MIDPOINT=0)
#   wall     : immersed solid held by the penalty attachment term of G, eq. (1d), beta = 2e7 dyn/cm^4
#              (FIXED_BRINKMAN_WALL=0); leaflet attachment extensions tethered as well (VALVE_TETHER=1)
# Grid 16x16x64 (H=0.25), dt=1e-4, 2 mmHg inlet waveform, T=1.5 s.
#
# Usage (from this directory, DOLFINx 0.10 env with afsic built):
#   bash make_paper_mesh.sh                       # once: writes data/mesh_paper/
#   bash run_paper_method.sh [out_dir]            # serial
#   NP=32 bash run_paper_method.sh [out_dir]      # MPI (ALLOW_PARALLEL_DUAL=1; work identity checked at start)
#   RESUME=1 NP=32 bash run_paper_method.sh out   # continue from out/checkpoint.npz (same NP)
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
np=${NP:-1}
out=${1:-data/paper_method_1p5s}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 AFSI_OFFLINE=1
export IB_DIRECT_LOAD=1 FE_WEIGHTED_TRANSFER=0 COUPLING_MIDPOINT=0 ALLOW_PARALLEL_DUAL=1
export INCREMENTAL_PRESSURE=0 SKEW_CONVECTION=0 CONVECTION_SCALE=1
export FIXED_BRINKMAN_WALL=0 VALVE_TETHER=1 BETA=${BETA:-2.0e7}
export DT=${DT:-0.0001} NX=16 NY=16 NZ=64 H=0.25 P_AMPLITUDE_MMHG=${P_AMPLITUDE_MMHG:-2}
export MESH_DIR=${MESH_DIR:-$PWD/data/mesh_paper} RESUME=${RESUME:-0} NATIVE_Q2_SNAPSHOTS=1
export T_END=${T_END:-1.5}; export STEPS=${STEPS:-$(python -c "print(round($T_END/$DT))")}; export OUTPUT_EVERY=${OUTPUT_EVERY:-250} CHECKPOINT_EVERY=${CHECKPOINT_EVERY:-50} HISTORY_EVERY=${HISTORY_EVERY:-50}
export OUTPUT_PATH="$PWD/$out"
mkdir -p "$OUTPUT_PATH"
if [ "$np" = "1" ]; then
  python -u main.py 2>&1 | tee -a "$out.log"
else
  mpiexec -n "$np" python -u main.py 2>&1 | tee -a "$out.log"
fi
