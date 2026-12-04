#!/usr/bin/env bash
# Experimental variant r3 (the AFSI run currently described in Section 4.7 of the submitted draft):
# FE-weighted transfer, incremental pressure, skew convection, midpoint coupling, fixed Brinkman wall.
# NOT the method of Section 3; kept only so the draft's numbers can be reproduced.
#
# Repeats the draft run's exact schedule, then checks the result against paper_reference_r3/:
#   zero-load check (4 steps, no pressure; leaflets must stay at rest)
#   stage 1  t = 0    -> 0.05 s  (500 steps,  history every 25 steps)
#   stage 2  t = 0.05 -> 0.25 s  (restart from the step-500 checkpoint, history every 50)
#   stage 3  t = 0.25 -> 1.5 s   (restart from the step-2500 checkpoint, history every 50)
# The restarts matter: main.py also writes a history row at the last step of each stage (499, 2499).
#
# Usage: NP=16 bash run_r3_weighted.sh [out_dir]   (mesh: mesh_r3/, the draft run's own mesh files)
#   16 MPI ranks: about 7 h on a Threadripper PRO 9965WX, 10.5 h on an EPYC 9654.
#   STAGES="2 3" continues an interrupted run from the stage given (same NP and out_dir).
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
np=${NP:-16}
out=${1:-data/r3_weighted_1p5s}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 AFSI_OFFLINE=1
export DT=0.0001 FIXED_BRINKMAN_WALL=1 IB_DIRECT_LOAD=1 FE_WEIGHTED_TRANSFER=1 SKEW_CONVECTION=1 CONVECTION_SCALE=1 INCREMENTAL_PRESSURE=1 COUPLING_MIDPOINT=1
export MESH_DIR=${MESH_DIR:-$PWD/mesh_r3} NX=16 NY=16 NZ=64 H=0.25 NATIVE_Q2_SNAPSHOTS=1
export OUTPUT_EVERY=250 CHECKPOINT_EVERY=50
mkdir -p "$out"; out=$(cd "$out" && pwd)

run() {  # run <log> ; parameters come from the environment
  mpiexec -n "$np" python -u main.py >> "$1" 2>&1
}

for stage in ${STAGES:-0 1 2 3}; do
  case $stage in
    0) echo "zero-load check"
       RESUME=0 P_AMPLITUDE_MMHG=0 T_END=0.0004 STEPS=4 OUTPUT_EVERY=4 CHECKPOINT_EVERY=4 HISTORY_EVERY=1 \
         OUTPUT_PATH="$out/zero_load" run "$out/zero_load.log"
       python - "$out/zero_load/snapshot_000004.npz" <<'EOF'
import sys, numpy as np
s = np.load(sys.argv[1]); d = float(np.linalg.norm(s['valve_d'], axis=1).max()); u = float(np.abs(s['u_q2']).max())
assert np.isfinite(d) and np.isfinite(u) and d < 1e-8 and u < 1e-5, f"zero-load check failed: max|d| = {d}, max|u| = {u}"
print(f"zero-load check passed: max|d| = {d:.3g} cm, max|u| = {u:.3g} cm/s")
EOF
       ;;
    1) echo "stage 1: 0 -> 0.05 s"
       RESUME=0 P_AMPLITUDE_MMHG=2 T_END=0.05 STEPS=500 HISTORY_EVERY=25 OUTPUT_PATH="$out/run" run "$out/run.log"
       cp "$out/run/checkpoint.npz" "$out/checkpoint_step500.npz" ;;
    2) echo "stage 2: 0.05 -> 0.25 s"
       RESUME=1 P_AMPLITUDE_MMHG=2 T_END=0.25 STEPS=2500 HISTORY_EVERY=50 OUTPUT_PATH="$out/run" run "$out/run.log"
       cp "$out/run/checkpoint.npz" "$out/checkpoint_step2500.npz" ;;
    3) echo "stage 3: 0.25 -> 1.5 s"
       RESUME=1 P_AMPLITUDE_MMHG=2 T_END=1.5 STEPS=15000 HISTORY_EVERY=50 OUTPUT_PATH="$out/run" run "$out/run.log" ;;
    *) echo "unknown stage $stage" >&2; exit 2 ;;
  esac
done

python compare_r3_with_paper.py "$out/run" --mesh "$MESH_DIR" > "$out/paper_comparison.log" \
  && echo "reproduces the draft's Section 4.7 numbers (see $out/run/paper_comparison.json)" \
  || { echo "does NOT reproduce the draft; see $out/run/paper_comparison.json" >&2; exit 1; }
