# Reference results of the draft's Section 4.7 run (variant r3)

Recorded from the run that produced Section 4.7 of the submitted draft (euclid-34, Threadripper PRO 9965WX,
16 MPI ranks, conda-forge DOLFINx 0.10.0 / PETSc 3.25.6 / Hypre 3.2.0 / MPICH 5.0.1; 2026-11-09 to 11-10).

| file | content |
|---|---|
| `afsi_diagnostics.csv` | draft table: leaflet metrics every 250 steps, t = 0 to 1.5 s (verbatim) |
| `afsi_history.csv` | draft history: min J and max displacement, 313 rows (verbatim) |
| `summary.json` | draft summary (verbatim) |
| `leaflet_fingerprints.json` | sha256 and norms of the leaflet displacement at 0.05, 0.25, 0.5, 0.75, 1.0, 1.5 s, nodes in lexicographic order of their reference coordinates; regenerate with `compare_r3_with_paper.py --write-fingerprints selected_leaflets.npz` |
| `source_sha256.txt` | sha256 of `main.py`, `fe_transfer.py` and `ChorinSolver.py` as run |
| `mesh_meta.json` | `meta.json` of the mesh used (same parameters as `make_paper_mesh.sh`) |

The full displacement fields (`selected_leaflets.npz`, 13.7 MB) are not stored here.
