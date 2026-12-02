#!/usr/bin/env bash
# Wall and leaflet meshes used in the paper (Section 4.7): LS-DYNA ICFD "Advanced: Heart Valve" geometry,
# leaflets moved outwards by 1 mm, solid element size 0.03125 cm, attachment depth 0.125 cm, leaflets refined once.
# Expected (data/mesh_paper/meta.json): wall 3,015,468 tets / 587,118 nodes; valve 353,568 tets / 75,415 nodes.
# generate_mesh.py downloads the LS-DYNA example zip; behind a proxy set https_proxy first.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export H=0.125 H_SOLID=0.03125 VALVE_SHIFT=0.1 EXT=0.125 VALVE_REFINE=1
export MESH_DIR=${MESH_DIR:-$PWD/data/mesh_paper}
python generate_mesh.py
python - <<'EOF'
import json, os
m = json.load(open(os.path.join(os.environ["MESH_DIR"], "meta.json")))
print("wall tets", m["wall_tets"], "nodes", m["wall_nodes"], "| valve tets", m["valve_tets"], "nodes", m["valve_nodes"])
ok = (m["wall_tets"], m["valve_tets"]) == (3015468, 353568)
print("matches the paper mesh" if ok else "WARNING: differs from the paper mesh")
EOF
