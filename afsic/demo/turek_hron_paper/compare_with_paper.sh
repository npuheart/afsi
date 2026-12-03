#!/usr/bin/env bash
# Feed rerun Turek outputs (turek_hron_paper/results/<case>) through the archived analysis of the paper
# and diff the generated table with the manuscript. Usage: turek_compare.sh <case> [<case> ...]
# Each call works in a fresh directory ~/paper-reproduce/turek_mirror_rerun.XXXX (printed at the end).
set -euo pipefail
O=$HOME/paper-reproduce/turek_mirror_orig
R=$HOME/paper-reproduce/afsi/afsic/demo/turek_hron_paper/results
M=$(mktemp -d "$HOME/paper-reproduce/turek_mirror_rerun.XXXX")
cp -r "$O"/. "$M"/
D=$M/docs/turek_results_20261019/data
for c in "$@"; do
  step=$("$HOME"/paper-reproduce/env/bin/python -c "import json;print(json.load(open(\"$R/$c/status.json\"))[\"step\"])")
  cp "$R/$c/config.json" "$R/$c/metrics.csv" "$R/$c/status.json" "$R/$c/snapshot_$(printf %08d "$step").npz" "$D/$c/"
  cp "$R/meshes/$c/manifest.json" "$R/meshes/$c/mesh_preview.npz" "$D/meshes/$c/"
done
cd "$M" && MPLCONFIGDIR=/tmp/mpl "$HOME"/paper-reproduce/env/bin/python docs/turek_results_20261019/analyze.py > analyze.log 2>&1 || { tail -5 analyze.log; exit 1; }
if diff <(sed 1d benchmarks/turek-results-generated.tex) <(sed 1d paper_generated.tex) > table.diff; then echo "TABLE IDENTICAL"; else echo "table differs:"; cat table.diff; fi
echo "mirror: $M"
