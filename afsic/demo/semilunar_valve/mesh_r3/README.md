# Mesh of the draft's Section 4.7 run (variant r3)

The mesh files read by the run behind Section 4.7 of the submitted draft, copied byte for byte
(written 2026-11-03; `SHA256SUMS` lists their hashes). `run_r3_weighted.sh` and
`compare_r3_with_paper.py` use this directory by default.

| file | content |
|---|---|
| `wall.xdmf`, `wall.h5` | vessel wall: 587,118 nodes, 3,015,468 tets (P1) |
| `valve.xdmf`, `valve.h5` | three leaflets: 75,415 nodes, 353,568 tets (P1) |
| `valve_part.npy` | leaflet label (3, 4, 5) of every valve tet, in file order |
| `meta.json` | generation parameters (H = 0.125, H_SOLID = 0.03125, wall thickness 0.2, 6 wall layers, valve shift 0.1) and quality checks |

Coordinates are in cm with the vessel axis on x = y = 0 (wall z from -4 to 14.2); `main.py` shifts them
into the fluid box when it reads them. `make_paper_mesh.sh` uses the same parameters but is not guaranteed to reproduce these files node for node.

Check: `sha256sum -c SHA256SUMS`.
