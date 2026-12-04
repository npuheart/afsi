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
python -m pip install meshio h5py            # needed for the aortic-valve meshes and their checker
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
update, and a vessel wall held by the penalty attachment term.

#### The draft's Section 4.7 run (variant r3)

The numbers and leaflet figures currently in Section 4.7 of the submitted draft come from the experimental
variant r3, not from the Section 3 method: FE-weighted transfer, incremental pressure, skew-symmetric
convection, midpoint coupling and a fixed Brinkman wall, on 16 MPI ranks. `run_r3_weighted.sh` repeats that
run exactly and checks it against the draft:

```bash
cd afsic/demo/semilunar_valve
(cd mesh_r3 && sha256sum -c SHA256SUMS)          # the draft run's mesh, committed (50 MB)
NP=16 bash run_r3_weighted.sh                    # -> data/r3_weighted_1p5s/, about 7 h (9965WX) to 10.5 h (EPYC 9654)
```

`mesh_r3/` holds the mesh files the draft run read, byte for byte (`meta.json`, `valve.{xdmf,h5}`,
`wall.{xdmf,h5}`, `valve_part.npy`; wall 3,015,468 tets, valve 353,568 tets). `make_paper_mesh.sh` uses the
same parameters, but a regenerated mesh is not guaranteed to be node-for-node identical, and the checker
compares the full leaflet fields node by node, so the reproduction uses the committed mesh.

The script follows the draft run's schedule, not a single continuous run: a 4-step zero-load check, then
0 -> 0.05 s (history every 25 steps), a restart to 0.25 s and a restart to 1.5 s (history every 50 steps).
`main.py` also writes a history row at the last step of each stage, so only this schedule produces every row
of the draft's history. An interrupted run continues with `STAGES="3" NP=16 bash run_r3_weighted.sh` (same
`NP` and output directory).

At the end it runs `compare_r3_with_paper.py`, which recomputes the draft's leaflet metrics (central
clearance, volume ratio, min J, central median and maximum displacement; same definitions as the draft's
`prepare_paper.py`) and compares them, the history and the full leaflet displacement fields at 0.05, 0.25,
0.5, 0.75, 1.0 and 1.5 s with `paper_reference_r3/`. It needs numpy, scipy and h5py, and can be run on a
run in progress: `python compare_r3_with_paper.py data/r3_weighted_1p5s/run --until 0.5`.

What "reproduced" means here: the 16-rank solve is not bitwise deterministic. Rerunning the draft's own code
on the same machine, environment and rank count gives leaflet metrics that differ from the draft by about
1e-10 (relative) and full displacement fields by about 1e-12. The checker therefore passes when every
compared quantity agrees within 1e-6 relative (`--rtol`), well below the printed precision, and reports
separately whether the result is bit-identical. Applied to the draft run's own output it passes with all
history rows and all six leaflet fields bit-identical.

The code on this branch differs from the draft run's source (`paper_reference_r3/source_sha256.txt`) only by
options that are off in r3 (grad-div, drag, `NO_CONVECTION`, `CHORIN_VISC_CN`, `MOMENTUM_LU`), the
`ALLOW_PARALLEL_DUAL` guard, the offline switch for swanlab, and moving the linear-solver failure checks into
`ChorinSolver._check` (enabled by `check_convergence=True`); the C++ extension sources are unchanged.
`fe_transfer.py` is identical.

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
| 4.7 aortic valve | Section 3 method: not rerun (unstable at dt=1e-4, see REVISION notes). Draft run r3: rerun from t = 0 with the draft's own code on the draft's machine (Threadripper 9965WX, 16 ranks) agrees with the draft within 2e-10 relative so far (to 0.65 s, 2026-12-04); a second rerun on epyc-9654 and a run of this branch's `run_r3_weighted.sh` are in progress | leaflet figures not redrawn |
| App. C sphere | complete: monitor.csv agrees with the original run to 1e-6; table rows (t = 2.001, 5, 10), peak at t = 5.077 and the old mean-position values reproduced; peak 0.1410 vs 0.1411 % (reference-volume convention). The revision tracks the centre node and surface nodes instead of the mean position | volume/Jacobian figure matches; `make_figures.py sphere_points` draws the new material-point figure from `sphere/solid_force.h5`; 3D renderings not redrawn |

The 2D valve table was produced by a code copy that no longer exists. Serial and 8-rank LU runs give the same
numbers to about 0.2 %, so the process count does not explain the remaining differences. The paper's area change
is the largest |area change| in the sampling window (not the final value). The dof-to-dof run passes the paper's
J range [0.604, 4.685] and area change 3.3 % at t = 0.192 s, i.e. it follows the same blow-up about 0.007 s earlier.
The J minimum (0.931 vs 0.940) is the one entry we could not trace; the deleted code may have sampled J differently.
`valve_metrics.py` in `paper_runs/` computes the table from the CSV.
