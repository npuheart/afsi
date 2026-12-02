# PCA mean LV AFSI run

Requested on 2026-11-04. Preview was rendered first with PyVista. Sharp basal edges use split rendering normals, with source coordinates preserved.

The latest upstream AFSI main is frozen in the isolated checkout `~/afsi-pca-mean-20261104`. Its IPCS module lacks the direct-load and grad-div switches used for the paper. `code/IPCSSolver_paper.py` is the corresponding module from local committed AFSI revision 25cbace, kept as an explicit run adapter. The installed upstream C++ coupling supplies interpolation/spreading. Source hashes are recorded in each output config.

Frozen reference model/material modules and mesh arrays are in `code/reference` and `mesh`. Physical settings are in task.json and each config.json. The mesh archive contains exact original geometry, topology, facet tags, fibers and sheets. The driver maps original cell IDs to the cellwise fields and verifies centroids, volumes, unit norms and boundary areas after MPI partitioning.

The native environment is separate from existing jobs. Follow the cloned install.md using DOLFINx 0.10.0 and MPICH. Logs retain installation failures and build provenance.

Before production, complete zero-load steps and pressure-loaded equal-configuration MPI benchmarks. Time after setup, preserve failed attempts, and select the fastest admissible tested rank count. Full physical duration remains one second.

Outputs include monitor.csv, atomic status/latest-checkpoint JSON, latest two MPI checkpoints, P2 solid snapshots, and Q1-interpolated visualization velocity plus pressure in XDMF. Full Q2 fluid state remains in checkpoints. All times refer to end-of-step state, with load_time_s recorded separately.

The prescribed HO-PDF material variant, outer closed-cube boundaries, Peskin kernel and basal attachment correspond to the previous LV configuration. They are recorded explicitly in the cardiac checklist in task.json.

## Runtime and performance checks

The clean environment imports DOLFINx 0.10.0, PETSc/petsc4py 3.25.6, Basix 0.10.0 and UFL 2025.2.1. The upstream C++ extension is compiled from main revision 99df0ff. `runtime.json` records its installed binary hash. Repository 2D and 3D checks passed under four MPI ranks.

The run adapter now has opt-in reuse of constant mass, viscosity and grad-div contributions to the momentum matrix. The time-varying convection matrix is assembled every step. The summed matrix was compared with full assembly at a nonzero-flow state, with relative Frobenius error about 4.8e-15. Generic and zero homogeneous boundary lifting were compared. Velocity and pressure checkpoints from the optimized path agree with the baseline within 4e-8 relative L2 in the tested startup window. These are operator and implementation checks.

The production linear choices are BiCGSTAB/Jacobi for momentum, CG/BoomerAMG for pressure and CG/Jacobi for correction, all with rtol=1e-8 and atol=1e-12. A correction-mass AMG pilot was slower and was deliberately stopped. Baseline and rejected performance evidence is retained in separate directories and code_history.

Core tests include 4, 8, 16, 28 and 56 physical-core MPI configurations, plus a 112-logical-thread test on the 56-core host. Startup and the matrix-comparison step are excluded from steady timing. The fastest two are repeated before production. Read `optimized_MPI_benchmarks.json`, `selected_MPI.json`, `commands.jsonl`, `pipeline_status.json` and `optimized_pipeline_v2.log` for the measured choice and exact commands.

After the full cycle, automatic observers generate monitor-history figures and audit each saved P2 state using the degree-three Jacobian polynomial's Bernstein bounds. The audit records positive bounds, unresolved bounds and explicitly sampled Jacobians separately. `jacobian_audit.json` and `verification.json` contain the quantitative outcomes.
