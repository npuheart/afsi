"""Extract fluid speed and leaflet positions of the 2D valve (demo_340) at the paper snapshot times.

    python extract_valve_snapshots.py <run_dir> <out.npz> [t1 t2 ...]   (default 2.0 2.25 2.5 2.75 3.0)

<run_dir> is the OUTPUT_PATH of the dual-spreading run (velocity.h5, solid_force.h5 written by
demo_340 every 0.01 s).
"""
import sys

import h5py
import numpy as np

run, out = sys.argv[1], sys.argv[2]
want = [float(t) for t in sys.argv[3:]] or [2.0, 2.25, 2.5, 2.75, 3.0]


def nearest(group, t):
    keys = list(group.keys())
    times = np.array([float(k.replace("_", ".")) for k in keys])
    k = int(np.argmin(np.abs(times - t)))
    return keys[k], times[k]


fv = h5py.File(f"{run}/velocity.h5", "r")
fs = h5py.File(f"{run}/solid_force.h5", "r")
x = fv["Mesh/mesh/geometry"][:, :2]
uname = list(fv["Function"].keys())[0]
data = {"fluid_x": x}
got = []
for i, t in enumerate(want):
    k, tt = nearest(fv["Function"][uname], t)
    u = fv["Function"][uname][k][:, :2]
    data[f"speed_{i}"] = np.linalg.norm(u, axis=1)
    ks, _ = nearest(fs["Function"]["solid_coords_io"], t)
    data[f"solid_{i}"] = fs["Function"]["solid_coords_io"][ks][:, :2]
    got.append(tt)
data["times"] = np.array(got)
np.savez_compressed(out, **data)
print("snapshot times", got)
