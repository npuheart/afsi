# Reproducing the AFSI paper (IJNMBE submission)

This branch (`paper-reproduce`) collects, in one place, the code for every numerical example of the
paper *An all-finite-element nodal immersed boundary framework (AFSI)*. Each example below gives the
directory, the command and the paper section it reproduces. All commands are run from the example's
own directory.

## Environment

DOLFINx 0.10 (conda-forge), PETSc 3.25, Python 3.12, with the `afsic` C++ extension built from this
branch:

```bash
conda activate afsi-dolfinx                  # any env with fenics-dolfinx=0.10, cmake, a C++ compiler, nanobind, scikit-build-core
python -m pip install --no-build-isolation -v ./afsic
python -m pip install meshio h5py            # only needed to regenerate the aortic-valve meshes
export AFSI_OFFLINE=1                        # no swanlab / network calls
python -c "import afsic; print(afsic.__file__)"   # must point into this checkout
```

If the environment already has an editable `afsic` from another checkout, its import hook takes
precedence over `PYTHONPATH`; uninstall it first (`pip uninstall afsic`), otherwise the demos run the
other checkout's solvers.

The exact package list used for the reruns is `paper-environment-explicit.txt`
(`conda create -n afsi-paper --file paper-environment-explicit.txt`).

## Examples

| Paper | Example | Directory | Fluid solver |
|---|---|---|---|
| 4.1 | Static annular solid (pre-stressed) | `afsic/demo/demo_423` | IPCS and Chorin |
| 4.2 | Lid-driven cavity with a disk | `afsic/demo/demo_336` | IPCS and Chorin |
| 4.3 | Modified Turek–Hron FSI2 | `afsic/demo/demo_402` | IPCS, gamma = 10 mu |
| 4.4 | Cook's membrane | `afsic/demo/demo_441` | Chorin |
| 4.5 | Idealized 2D valve | `afsic/demo/demo_340` | IPCS and Chorin |
| 4.6 | PCA-mean left ventricle | `afsic/demo/pca_mean_lv` | IPCS (paper form, `code/IPCSSolver_paper.py`) |
| 4.7 | Idealized aortic valve (3D) | `afsic/demo/semilunar_valve` | Chorin (Algorithm 1) |
| App. C | Lid-driven cavity with a sphere (3D) | `afsic/demo/sphere_eq44` | Chorin (`ChorinSolver_75d49d9.py`) |

### 4.1, 4.2 and 4.5 — annulus, disk, 2D valve

`afsic/demo/paper_runs/run_paper.sh` runs all cases of these three sections (convergence, time-step
and spreading-mode studies; disk with and without grad-div; valve with dual and dof-to-dof spreading).

```bash
cd afsic/demo/paper_runs
NP=8 bash run_paper.sh annulus     # Section 4.1 and Appendix B tables
NP=8 bash run_paper.sh disk        # Section 4.2 (64x64, T=10, gamma = 0 and 1)
NP=8 bash run_paper.sh valve       # Section 4.5 (128x32, dt = 1/16000, T = 3 s, dual vs dof-to-dof)
```

Results go to `paper_runs/results/`. See `paper_runs/README.md` for every case.

### 4.3 — Turek–Hron

Two resolutions, IPCS, gamma = 10 mu, T = 10 s (paper Table "Turek–Hron discretizations"):

```bash
cd afsic/demo/demo_402
MESH_SIZE=0.4881 python generate_mesh.py
SOLVER=ipcs GRAD_DIV_RATIO=10 NX=252 NY=42 DT=5e-5   T=10 mpiexec -n 16 python main.py
MESH_SIZE=0.2440 python generate_mesh.py
SOLVER=ipcs GRAD_DIV_RATIO=10 NX=504 NY=84 DT=2.5e-5 T=10 mpiexec -n 32 python main.py
```

### 4.4 — Cook's membrane

`(M, N) = (8, 13)` and `(16, 25)`; `dt = 1e-3 (13/N)` s; load ramp 20 s, final time 50 s:

```bash
cd afsic/demo/demo_441
M=8  BETA_MULT=10 python main.py
M=16 BETA_MULT=10 python main.py
```

### 4.6 — PCA-mean left ventricle

N = 32 fluid cells per direction, P2 solid, dt = 5e-5 s, T = 1 s (20,000 steps):

```bash
cd afsic/demo/pca_mean_lv
NP=56 ./run.sh full_cycle
```

### 4.7 — Aortic valve

Meshes from the LS-DYNA ICFD example *Advanced: Heart Valve* (downloaded by `generate_mesh.py`):

```bash
cd afsic/demo/semilunar_valve
bash make_paper_mesh.sh                          # data/mesh_paper/, checks the tet counts
NP=32 bash run_paper_method.sh                   # method of Section 3: dual spreading, Chorin, explicit update
```

`run_paper_method.sh` uses only the method of Section 3: unweighted interpolation with dual
spreading, Algorithm 1 (non-incremental Chorin, explicit convection, gamma = 0), explicit structural
update, and a vessel wall held by the penalty attachment term. `run_r3_weighted.sh` reproduces the
earlier experimental variant (FE-weighted transfer, skew convection, midpoint coupling, Brinkman wall)
and is kept only for comparison.

### Appendix C — sphere

Chorin, dt = 1e-3, T = 10:

```bash
cd afsic/demo/sphere_eq44
NP=48 ./launch.sh full_T10
```

## Status of the reruns

| Example | Runs on this branch | Compared with the paper |
|---|---|---|
| 4.1–4.7, App. C | see `paper_runs/results/` and each demo's output | in progress |

This table is updated as each rerun finishes.
