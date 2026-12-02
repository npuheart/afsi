#!/usr/bin/env bash
# Section 4.3 (modified Turek-Hron) exactly as in the paper: archived runner run_turek.py
# (sha256 f5bcc3d0..., the hash recorded in both paper run manifests), IPCS, gamma = 100 (= 10 mu),
# dual transfer, T = 10 s, no ramp, kappa_hat = 1.
#   grid252: 252 x 42 cells, dt = 5e-5,   solid hmax = 0.5*246/252 cm
#   grid504: 504 x 84 cells, dt = 2.5e-5, solid hmax = 0.5*246/504 cm
# Usage: NP=8 bash run_paper.sh grid252 [out_root]   (the paper runs used 8 MPI ranks)
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
case=${1:?grid252 or grid504}; root=${2:-$PWD/results}; np=${NP:-8}
case $case in
  grid252) nx=252; dt=5e-5 ;;
  grid504) nx=504; dt=2.5e-5 ;;
  *) echo "unknown case $case" >&2; exit 2 ;;
esac
hmax=$(python -c "print(.5*246/$nx)")
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 AFSI_OFFLINE=1
mkdir -p "$root/meshes"
[ -f "$root/meshes/$case/manifest.json" ] || python prepare_mesh.py --out "$root/meshes/$case" --hmax "$hmax"
mpiexec -n "$np" python -u run_turek.py --out "$root/$case" --mesh "$root/meshes/$case" \
  --nx "$nx" --dt "$dt" --T 10 --gamma 100 --ramp 0 --kappa-hat 1
