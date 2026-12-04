"""Compare an r3 aortic-valve run with the numbers recorded for the submitted draft (Section 4.7).

    python compare_r3_with_paper.py RUN_OUTPUT [--mesh data/mesh_paper] [--until T]

RUN_OUTPUT holds snapshot_*.npz and history.csv (OUTPUT_PATH of main.py). The leaflet metrics are the
ones of the draft's prepare_paper.py: central clearance, volume ratio, min J, central median and maximum
displacement. Reference values are in paper_reference_r3/: the draft's afsi_diagnostics.csv and
afsi_history.csv verbatim, and leaflet_fingerprints.json, the sha256 of the full leaflet displacement
field at 0.05, 0.25, 0.5, 0.75, 1.0 and 1.5 s with nodes in lexicographic order of their reference
coordinates (independent of mesh numbering). --until T compares only t <= T, for a run in progress.

Writes RUN_OUTPUT/paper_comparison.json and exits 0 only if every compared quantity agrees with the draft
within --rtol (default 1e-6). The MPI solve is not bitwise deterministic: a rerun on the same machine,
environment and rank count differs by about 1e-10, so bit_identical is reported but not required.
history.csv stores 7 significant digits, so its rows usually match exactly.

--write-fingerprints SELECTED_LEAFLETS_NPZ regenerates leaflet_fingerprints.json from the draft bundle.
"""
from pathlib import Path
import argparse, csv, hashlib, json, sys
import numpy as np

HERE = Path(__file__).resolve().parent
REF = HERE / 'paper_reference_r3'
SELECTED = [.05, .25, .5, .75, 1., 1.5]


def canonical_order(ref):
    return np.lexsort((ref[:, 2], ref[:, 1], ref[:, 0]))


def fingerprint(ref, disp):
    d = np.ascontiguousarray(disp[canonical_order(ref)], dtype='<f8')
    n = np.linalg.norm(d, axis=1)
    return dict(sha256=hashlib.sha256(d.tobytes()).hexdigest(), max_norm_cm=float(n.max()), l2_cm=float(np.sqrt((d * d).sum())),
                l1_cm=float(n.sum()), component_sums_cm=d.sum(axis=0).tolist(), component_abs_max_cm=np.abs(d).max(axis=0).tolist())


def stats(fp):
    return np.array([fp['max_norm_cm'], fp['l2_cm'], fp['l1_cm'], *fp['component_abs_max_cm']])


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('run', type=Path, nargs='?')
ap.add_argument('--mesh', type=Path, default=HERE / 'data' / 'mesh_paper')
ap.add_argument('--until', type=float, default=np.inf)
ap.add_argument('--rtol', type=float, default=1e-6, help='largest relative difference accepted (default 1e-6)')
ap.add_argument('--write-fingerprints', type=Path, metavar='SELECTED_LEAFLETS_NPZ')
a = ap.parse_args()

if a.write_fingerprints:
    b = np.load(a.write_fingerprints)
    fp = {k: dict(time_s=float(b['time_' + k.split('_')[1]]), **fingerprint(b['reference_points'], b[k]))
          for k in sorted(b.files) if k.startswith('displacement_') and k != 'displacement_0'}
    (REF / 'leaflet_fingerprints.json').write_text(json.dumps(fp, indent=2) + '\n')
    print(json.dumps(fp, indent=2))
    sys.exit(0)
if a.run is None:
    ap.error('RUN_OUTPUT is required')

import h5py
from scipy.spatial import cKDTree

with h5py.File(a.mesh / 'valve.h5', 'r') as f:
    mesh_x = f['data0'][...]; tet = f['data1'][...].astype(np.int64)
snapshots = sorted(a.run.glob('snapshot_*.npz'))
if not snapshots:
    sys.exit(f'no snapshot_*.npz in {a.run}')
valve_xyz = np.load(snapshots[0])['valve_xyz']
for offset in ([0., 0., 0.], [2., 2., 4.]):  # mesh files are stored with the box at the origin or at (2, 2, 4)
    ref = mesh_x + offset
    dist, mapping = cKDTree(valve_xyz).query(ref)
    if dist.max() < 1e-9:
        break
else:
    sys.exit('valve mesh does not match the run (max node distance %.3g cm)' % dist.max())

faces = np.concatenate([tet[:, [0, 1, 2]], tet[:, [0, 1, 3]], tet[:, [0, 2, 3]], tet[:, [1, 2, 3]]])
_, ids, count = np.unique(np.sort(faces, axis=1), axis=0, return_index=True, return_counts=True)
surface = faces[ids[count == 1]]
H = (ref[tet[:, 1:]] - ref[tet[:, :1]]).transpose(0, 2, 1)
vol = abs(np.linalg.det(H)) / 6
gradient = np.einsum('ak,ekj->eaj', np.array([[-1., -1., -1.], [1, 0, 0], [0, 1, 0], [0, 0, 1]]), np.linalg.inv(H))
rad = np.linalg.norm(ref[:, :2] - 2, axis=1)
central = (rad > .35) & (rad < .8) & (ref[:, 2] > 4.2) & (ref[:, 2] < 5.1)


def clearance(x):
    """Smallest distance (mm) from the valve axis to the leaflet surface projected on the xy plane."""
    q = x[surface, :2] - 2; p0, p1, p2 = q[:, 0], q[:, 1], q[:, 2]
    cross = lambda u, v: u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    area = cross(p1 - p0, p2 - p0); c01, c12, c20 = cross(p0, p1), cross(p1, p2), cross(p2, p0)
    inside = ((c01 >= -1e-13) & (c12 >= -1e-13) & (c20 >= -1e-13) | (c01 <= 1e-13) & (c12 <= 1e-13) & (c20 <= 1e-13)) & (abs(area) > 1e-13)
    if inside.any():
        return 0.
    best = np.inf
    for s, e in [(p0, p1), (p1, p2), (p2, p0)]:
        d = e - s; t = np.clip(-np.einsum('ij,ij->i', s, d) / np.maximum(np.einsum('ij,ij->i', d, d), 1e-30), 0, 1)
        best = min(best, float(np.linalg.norm(s + t[:, None] * d, axis=1).min()))
    return 20 * best


rows = {0.0: dict(central_clearance_mm=clearance(ref), volume_ratio=1., snapshot_min_J=1.,
                  central_median_displacement_mm=0., max_displacement_mm=0.)}
prints = {}
for path in snapshots:
    s = np.load(path); t = float(s['t'])
    if t > a.until + 1e-12:
        continue
    disp = s['valve_d'][mapping]
    J = np.linalg.det(np.eye(3) + np.einsum('eai,eaj->eij', disp[tet], gradient))
    rows[round(t, 9)] = dict(central_clearance_mm=clearance(ref + disp), volume_ratio=float(np.dot(J, vol) / vol.sum()),
                             snapshot_min_J=float(J.min()),
                             central_median_displacement_mm=float(np.median(np.linalg.norm(disp[central], axis=1)) * 10),
                             max_displacement_mm=float(np.linalg.norm(disp, axis=1).max() * 10))
    if any(abs(t - v) < 1e-9 for v in SELECTED):
        prints[f'displacement_{round(t * 1e4):06d}'] = fingerprint(ref, disp)


def compare(name, new, old):
    new = np.asarray(new, float); old = np.asarray(old, float)
    absd = float(np.max(np.abs(new - old))) if new.size else 0.
    scale = float(np.max(np.abs(old))) if old.size else 0.
    return dict(quantity=name, n=int(new.size), bit_identical=bool(np.array_equal(new, old)),
                max_abs_diff=absd, max_rel_diff=absd / scale if scale else absd)


details = []
with (REF / 'afsi_diagnostics.csv').open() as f:
    paper = {round(float(r['time_s']), 9): r for r in csv.DictReader(f) if float(r['time_s']) <= a.until + 1e-12}
missing = sorted(set(paper) - set(rows)); common = sorted(set(paper) & set(rows))
for col in ['central_clearance_mm', 'volume_ratio', 'snapshot_min_J', 'central_median_displacement_mm', 'max_displacement_mm']:
    details.append(compare(f'diagnostics.{col}', [rows[t][col] for t in common], [float(paper[t][col]) for t in common]))

ph = np.genfromtxt(REF / 'afsi_history.csv', delimiter=',', names=True)
ph = ph[ph['time_s'] <= a.until + 1e-12]
nh = np.genfromtxt(a.run / 'history.csv', delimiter=',', names=True)
where = {round(float(t), 9): i for i, t in enumerate(np.atleast_1d(nh['t']))}
pairs = [(k, where[round(float(t), 9)]) for k, t in enumerate(ph['time_s']) if round(float(t), 9) in where]
hist_missing = len(ph) - len(pairs)
pk = [p for p, _ in pairs]; nk = [n for _, n in pairs]
details.append(compare('history.min_J', np.atleast_1d(nh['min_J'])[nk], ph['min_J'][pk]))
details.append(compare('history.max_displacement_cm', np.atleast_1d(nh['valve_max_disp'])[nk], ph['max_displacement_cm'][pk]))

paper_fp = json.loads((REF / 'leaflet_fingerprints.json').read_text())
fp_missing = []
for k, v in paper_fp.items():
    if v['time_s'] > a.until + 1e-12:
        continue
    if k not in prints:
        fp_missing.append(k); continue
    new, old = stats(prints[k]), stats(v)
    rel = float(np.max(np.abs(new - old) / np.abs(old)))
    details.append(dict(quantity=f'leaflets.{k}', n=len(old), bit_identical=prints[k]['sha256'] == v['sha256'],
                        max_abs_diff=float(np.max(np.abs(new - old))), max_rel_diff=0. if prints[k]['sha256'] == v['sha256'] else rel))

reproduced = (not missing and not hist_missing and not fp_missing and all(d['max_rel_diff'] <= a.rtol for d in details))
out = dict(run=str(a.run), rtol=a.rtol, bit_identical=all(d['bit_identical'] for d in details),
           worst_rel_diff=max(d['max_rel_diff'] for d in details), compared_until_s=max(common) if common else None, snapshot_times=len(common),
           snapshot_times_missing=missing, history_rows=len(pairs), history_rows_missing=hist_missing,
           leaflet_fields=sum(d['quantity'].startswith('leaflets.') for d in details), leaflet_fields_missing=fp_missing,
           reproduced=reproduced, details=details)
(a.run / 'paper_comparison.json').write_text(json.dumps(out, indent=2) + '\n')
print(json.dumps(out, indent=2))
sys.exit(0 if reproduced else 1)
