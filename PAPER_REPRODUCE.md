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
| 4.3 | Modified Turek–Hron FSI2 | `afsic/demo/turek_hron_paper` | IPCS, gamma = 10 mu |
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

Results go to `paper_runs/results/`. See `paper_runs/README.md` for every case. The annulus
pressure error of the paper tables is `e_p_L2_quad` (analytic pressure, 32x32 Gauss points per cell);
`e_p_L2` compares nodal values only and is smaller.

### 4.3 — Turek–Hron

The paper results were computed with the runner archived in the paper repository
(`docs/turek_code/run_turek.py`, sha256 `f5bcc3d0…`, the hash recorded in both run manifests), not with
`demo_402`. It is copied unchanged into `afsic/demo/turek_hron_paper/`. IPCS, gamma = 100 (= 10 mu),
dual transfer, T = 10 s, no ramp; the paper runs used 8 MPI ranks.

```bash
cd afsic/demo/turek_hron_paper
NP=8 bash run_paper.sh grid252          # 252 x 42, dt = 5e-5   -> results/grid252
NP=8 bash run_paper.sh grid504          # 504 x 84, dt = 2.5e-5 -> results/grid504
```

`analysis/analyze.py` is the script that wrote `benchmarks/turek-results-generated.tex` and
`figures/turek/{histories,vorticity}.pdf`; it expects the paper-repository layout (see its header).

### 4.4 — Cook's membrane

`(M, N) = (8, 13)` and `(16, 25)`; `dt = 1e-3 (13/N)` s; load ramp 20 s, final time 50 s; clamp penalty
beta = 1250 dyn/cm^3 (`BETA_MULT=10` times `0.125 h/dt`). Dual spreading is the default
(`IB_DIRECT_LOAD=1`); the earlier weak-body-force path (`IB_DIRECT_LOAD=0`) does not give the table.

```bash
cd afsic/demo/demo_441
M=8  BETA_MULT=10 python main.py                       # d_y = 0.784013
M=16 BETA_MULT=10 python main.py                       # d_y = 0.787465
M=8  BETA_MULT=5 DT_FACTOR=0.0005 python main.py       # dt = 5e-4 at fixed beta: d_y = 0.783991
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

### Revision figures (2026-12-03)

`make_figures.py annulus disk` draws the revised annulus field (Pa units, sampling line) and disk figure (one colour per solver, dashed gamma=0, solid gamma=1). `aortic_setup.py <semilunar_valve/data/mesh_paper> <out.png>` draws the Section 4.7 setup figure from the paper mesh.

## Status of the reruns (2026-12-03, epyc-9654 and xeon-8383, clean conda env)

| Paper | Tables | Figures (`paper_figures/make_figures.py`) |
|---|---|---|
| 4.1 annulus | all values of the refinement, time-step and spreading/grad-div tables reproduced (IPCS N=16: 9.4234e-3 printed 9.423e-3, paper 9.424e-3) | convergence, dt and field figures match |
| 4.2 disk | final area change 4.627/3.521/4.155/3.463 % vs 4.629/3.520/4.157/3.462 %; final mean positions within 0.001 | area/trajectory figure matches |
| 4.3 Turek–Hron | grid252 and grid504 complete. Through the archived analysis every table entry is identical except grid252 J_min 0.87954 vs 0.879534, grid504 drift 1.70465 vs 1.70498 % (both print as 1.705) and the round-off power residuals (4.1e-11 / 3.8e-11 vs 1.4e-11 / 9.1e-12) | `compare_with_paper.sh`; histories.pdf and vorticity.pdf identical to the paper at 100 dpi |
| 4.4 Cook | all three Chorin rows reproduced to every printed digit. IPCS rows added for the revision (`SOLVER=ipcs`, same BETA_MULT/DT_FACTOR): d_y 0.783969 / 0.787437 / 0.783971 cm, area 0.3267 / 0.3287 / 0.3267 %, clamp slip 0.03381 / 0.03450 / 0.03381 cm | history figure overlays IPCS (dashed) when `<runs>/cook_ipcs` exists; geometry figure matches |
| 4.5 2D valve | dual (serial LU): max abs u 9.219 vs 9.221 (8 ranks: 9.203), largest area change in steps 6500-48000 0.021-0.022 vs 0.021 %, J [0.931,1.072] vs [0.940,1.074]; dof-to-dof: same blow-up path, non-finite at t=0.196 vs 0.203 s (serial and 8 ranks agree) | history and snapshot figures match |
| 4.6 LV | full cycle complete on xeon-8383 (56 ranks, 12.0 h): EDV 159.85 mL at 0.406 s, ESV 66.48 mL at 0.655 s, EF 58.4 %, peak p_endo 14.48 kPa, wall volume change min -0.571 %, J in [0.791, 1.172], power pairing error < 1e-15 W. The results subsection of the revision is written from this run | `paper_figures/lv_full_cycle.py <dir with monitor.csv, config.json, mean_arrays.npz, solid_*.npz> <out>` (history and longitudinal-section figures) |
| 4.7 aortic valve | not rerun (paper method unstable at dt=1e-4, see REVISION notes) | — |
| App. C sphere | complete: monitor.csv agrees with the original run to 1e-6; table rows (t = 2.001, 5, 10), peak at t = 5.077 and the old mean-position values reproduced; peak 0.1410 vs 0.1411 % (reference-volume convention). The revision tracks the centre node and surface nodes instead of the mean position | volume/Jacobian figure matches; `make_figures.py sphere_points` draws the new material-point figure from `sphere/solid_force.h5`; 3D renderings not redrawn |

The 2D valve table was produced by a code copy that no longer exists. Serial and 8-rank LU runs give the same
numbers to about 0.2 %, so the process count does not explain the remaining differences. The paper's area change
is the largest |area change| in the sampling window (not the final value). The dof-to-dof run passes the paper's
J range [0.604, 4.685] and area change 3.3 % at t = 0.192 s, i.e. it follows the same blow-up about 0.007 s earlier.
The J minimum (0.931 vs 0.940) is the one entry we could not trace; the deleted code may have sampled J differently.
`valve_metrics.py` in `paper_runs/` computes the table from the CSV.
