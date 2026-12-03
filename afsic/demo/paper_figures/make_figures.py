"""Redraw the result figures of the AFSI paper from rerun data on this branch.

Each function reads the outputs written by the run scripts listed in PAPER_REPRODUCE.md and writes
a PNG with the same name and layout as the figure in the paper (figures/*.png of the manuscript).

    python make_figures.py --runs <dir> --out <dir> [annulus disk cook valve sphere]

<runs> must contain (relative paths as produced on the reproduction machine):
    paper_runs/results/annulus_conv_{ipcs,chorin}_direct1_g0.json
    paper_runs/results/annulus_dt_{ipcs,chorin}_{1e-4,2.5e-5,6.25e-6}.txt
    paper_runs/results/annulus_field_N128_ipcs.npz            (demo_423 with FIELD_NPZ, N=128, IPCS)
    paper_runs/results/disk_{chorin,ipcs}_direct1_g{0,1.0}/disk_history_*.csv
    cook/metrics_{M8,M16,M8_halfdt}.csv, cook/snapshot_M16.npz  (demo_441, TAG=M8 / M16 / M8_halfdt)
    valve/valve_ipcs_direct{1,0}_g0_f45.csv, valve/snapshots.npz (extract_valve_snapshots.py)
    sphere/monitor.csv, sphere/mean_position.csv                (sphere_eq44)
"""
import argparse
import glob
import json
import os
import re

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402

plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})


def _read_number(path, key):
    m = re.search(re.escape(key) + r"\s*=\s*([-+0-9.eE]+)", open(path).read())
    return float(m.group(1))


# --------------------------------------------------------------------------- annulus (4.1)
def annulus(runs, out):
    R = os.path.join(runs, "paper_runs/results")
    conv = {s: json.load(open(f"{R}/annulus_conv_{s}_direct1_g0.json")) for s in ("ipcs", "chorin")}
    Ns = [16, 32, 64, 128]
    h = 1.0 / np.array(Ns)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.9))
    for key, a, ref, lab in [("e_p_L2_quad", ax[0], 1.5, r"$h^{3/2}$"), ("e_v_L2", ax[1], 2.0, r"$h^{2}$")]:
        for s, m, name in [("ipcs", "o", "IPCS"), ("chorin", "s", "Chorin")]:
            a.loglog(h, [conv[s]["errors"][str(n)][key] for n in Ns], marker=m, label=name)
        e0 = conv["ipcs"]["errors"]["16"][key]
        a.loglog(h, 0.93 * e0 * (h / h[0]) ** ref, "k--", label=lab)
        a.set_xticks(h, [f"1/{n}" for n in Ns])
        a.minorticks_off()
        a.set_xlabel(r"Fluid element size $h=1/N$")
        a.legend()
    ax[0].set_ylabel(r"$\|p_h-p_{\rm exact}\|_{L^2}$")
    ax[1].set_ylabel(r"$\|\mathbf{u}_h\|_{L^2}$")
    fig.tight_layout()
    fig.savefig(f"{out}/annulus_verified_convergence.png", dpi=200)
    plt.close(fig)

    dts = ["1e-4", "2.5e-5", "6.25e-6"]
    fig, a = plt.subplots(figsize=(5, 3.6))
    for s, m, name in [("ipcs", "o", "IPCS"), ("chorin", "s", "Chorin")]:
        a.loglog([float(d) for d in dts], [_read_number(f"{R}/annulus_dt_{s}_{d}.txt", "e_p_L2_quad") for d in dts],
                 marker=m, label=name)
    a.set_xlabel(r"$\Delta t$ (s)")
    a.set_ylabel(r"$\|p_h-p_{\rm exact}\|_{L^2}$")
    a.legend()
    fig.tight_layout()
    fig.savefig(f"{out}/annulus_verified_dt.png", dpi=200)
    plt.close(fig)

    d = np.load(f"{R}/annulus_field_N128_ipcs.npz")
    x, err, p, pe = d["x"], np.abs(d["err"]), d["p"], d["p_exact"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.9))
    sc = ax[0].tripcolor(x[:, 0], x[:, 1], err, cmap="magma", shading="gouraud")
    ax[0].set_aspect("equal")
    ax[0].grid(False)
    ax[0].axhline(0.5, color="w", ls="--", lw=1.0)              # sampling line of the right panel
    ax[0].set_xlabel("$x$ (m)")
    ax[0].set_ylabel("$y$ (m)")
    fig.colorbar(sc, ax=ax[0], label="Nodal pressure error (Pa)")
    line = np.isclose(x[:, 1], 0.5)
    order = np.argsort(x[line, 0])
    ax[1].plot(x[line, 0][order], p[line][order], label="IPCS")
    ax[1].plot(x[line, 0][order], pe[line][order], "k--", label="Analytical")
    ax[1].set_xlabel(r"$x$ (m) at $y=0.5$ m")
    ax[1].set_ylabel("Pressure (Pa)")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(f"{out}/annulus_verified_field.png", dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------------- disk (4.2)
def disk(runs, out):
    R = os.path.join(runs, "paper_runs/results")
    # one colour per fluid solver; dashed gamma=0, solid gamma=1
    cases = [("chorin", "0", r"Chorin, $\gamma=0$", "C0", "--"), ("chorin", "1.0", r"Chorin, $\gamma=1$", "C0", "-"),
             ("ipcs", "0", r"IPCS, $\gamma=0$", "C3", "--"), ("ipcs", "1.0", r"IPCS, $\gamma=1$", "C3", "-")]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.9))
    for s, g, lab, col, ls in cases:
        f = glob.glob(f"{R}/disk_{s}_direct1_g{g}/disk_history_*.csv")[0]
        d = np.genfromtxt(f, delimiter=",", names=True)
        t = np.concatenate([[0.0], d["t"]])
        area = np.concatenate([[0.0], 100 * (d["area_ratio"] - 1)])
        cx = np.concatenate([[0.6], d["cx"]])
        cy = np.concatenate([[0.5], d["cy"]])
        ax[0].plot(t, area, ls, color=col, label=lab)
        ax[1].plot(cx, cy, ls, color=col, label=lab)
        ax[1].plot(cx[-1], cy[-1], "o", color=col, mfc="w" if ls == "--" else col)
    ax[0].axhline(0, color="k", ls="--", lw=0.8)
    ax[0].set_xlabel("Time")
    ax[0].set_ylabel("Area change (%)")
    ax[0].legend()
    mk, = ax[1].plot(0.6, 0.5, "kx", ms=8)
    ax[1].set_xlabel("Mean material $x$")
    ax[1].set_ylabel("Mean material $y$")
    ax[1].legend([mk], ["Initial mean position"], loc="center", bbox_to_anchor=(0.64, 0.5))
    fig.tight_layout()
    fig.savefig(f"{out}/disk_verified_area_trajectory.png", dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------------- Cook (4.4)
def cook(runs, out):
    R = os.path.join(runs, "cook")
    # colour = mesh / time step; solid = Chorin (cook/), dashed = IPCS (cook_ipcs/, if present)
    cases = [("M8", "M=8, N=13", "C0"), ("M16", "M=16, N=25", "C3"), ("M8_halfdt", r"M=8, N=13, $\Delta t/2$", "C2")]
    solvers = [("Chorin", R, "-")]
    if os.path.isdir(os.path.join(runs, "cook_ipcs")):
        solvers.append(("IPCS", os.path.join(runs, "cook_ipcs"), "--"))
    panels = [("corner_dY", "Upper-right corner displacement (cm)"), ("area_change_pct", "Area change (%)"),
              ("clamp_max_disp", "Maximum clamp displacement (cm)"), ("uL2", r"$L^2$ fluid velocity norm")]
    fig, ax = plt.subplots(2, 2, figsize=(9, 6))
    for (key, title), a in zip(panels, ax.flat):
        for sname, sdir, ls in solvers:
            for tag, lab, col in cases:
                d = np.genfromtxt(f"{sdir}/metrics_{tag}.csv", delimiter=",", names=True)
                a.plot(d["t"], d[key], ls, color=col, lw=1.1, label=f"{sname}, {lab}")
        a.axvline(20, color="0.4", ls=":", lw=0.8)
        a.set_title(title, fontsize=10)
        a.set_xlabel("Time (s)")
    ax[0, 0].legend(fontsize=7, ncol=1)
    fig.tight_layout()
    fig.savefig(f"{out}/cook_verified_history.png", dpi=200)
    plt.close(fig)

    s = np.load(f"{R}/snapshot_M16.npz")
    M, MR = int(s["meta"][0]), int(s["meta"][1])
    sr, xy = s["solid_ref"], s["solid_coords"]
    tt = (sr[:, 0] - 3.25) / 4.8                      # structured indices on the (2M+1) x (2MR+1) node grid
    yb, yt = 3.5 + tt * 4.4, 7.9 + tt * 1.6
    ii = np.rint(tt * 2 * M).astype(int)
    jj = np.rint((sr[:, 1] - yb) / (yt - yb) * 2 * MR).astype(int)
    grid = -np.ones((2 * M + 1, 2 * MR + 1), dtype=int)
    grid[ii, jj] = np.arange(len(ii))
    assert (grid >= 0).all()
    quads = [[grid[2 * i, 2 * j], grid[2 * i + 2, 2 * j], grid[2 * i + 2, 2 * j + 2], grid[2 * i, 2 * j + 2]]
             for i in range(M) for j in range(MR)]
    polys = [xy[q] for q in quads]
    # J at cell centres: mean of the four vertex values of the P1 Jacobian field (J_x is the reference position)
    jv = np.array([s["J"][np.argmin(np.linalg.norm(s["J_x"] - sr[n], axis=1))] for n in range(len(xy))])
    Jc = np.array([jv[q].mean() for q in quads])
    ref = np.array([[3.25, 3.5], [8.05, 7.9], [8.05, 9.5], [3.25, 7.9], [3.25, 3.5]])
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.4))
    ax[0].add_collection(PolyCollection(polys, facecolor="C0", edgecolor="w", lw=0.4, alpha=0.7))
    ax[0].plot(ref[:, 0], ref[:, 1], "k--", label="Reference")
    ax[0].plot([], [], color="C0", label="Deformed")
    ax[0].set_title(f"M={M}, N=25, t=50 s")
    pc = PolyCollection(polys, array=Jc, cmap="coolwarm", edgecolor="0.5", lw=0.3)
    ax[1].add_collection(pc)
    ax[1].set_title("Local area ratio")
    fig.colorbar(pc, ax=ax[1], label="$J$ at cell centres")
    for a in ax:
        a.set_xlim(3.0, 8.3)
        a.set_ylim(3.2, 10.6)
        a.set_aspect("equal")
        a.grid(False)
        a.set_xlabel("$x$ (cm)")
        a.set_ylabel("$y$ (cm)")
    ax[0].legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(f"{out}/cook_verified_geometry.png", dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------------- 2D valve (4.5)
def _valve_rows(path):
    rows = [l.split(",") for l in open(path) if l.count(",") == 10]
    return np.array([[float(x) for x in r] for r in rows])


def valve(runs, out):
    R = os.path.join(runs, "valve")
    fig, ax = plt.subplots(2, 2, figsize=(9, 6), sharex=True)
    for D, lab, ls in [(1, "Dual", "-"), (0, "Nodal dof-to-dof", "--")]:
        d = _valve_rows(f"{R}/valve_ipcs_direct{D}_g0_f45.csv")
        ok = np.isfinite(d[:, 2])
        if not ok.all():
            ok[np.argmin(ok):] = False
        t = d[ok, 0]
        ax[0, 0].semilogy(t, d[ok, 1], ls, lw=1.1, label=lab)
        ax[0, 1].semilogy(t, d[ok, 2] - d[0, 2], ls, lw=1.1, label=lab)
        ax[1, 0].plot(t, d[ok, 4], ls, lw=1.1, label=lab)
        ax[1, 1].plot(t, d[ok, 5], ls, lw=1.1, label=lab)
    for a, title in zip(ax.flat, ["Kinetic energy", "Elastic energy relative to reference",
                                  "$x$-displacement of upper-leaflet probe",
                                  "$y$-displacement of upper-leaflet probe"]):
        a.set_title(title, fontsize=10)
        a.legend(fontsize=8)
    ax[0, 0].set_ylabel("Energy per unit thickness")
    ax[0, 1].set_ylabel("Energy per unit thickness")
    for a in ax[1]:
        a.set_xlabel("Time (s)")
        a.set_ylabel("Displacement (cm)")
    fig.tight_layout()
    fig.savefig(f"{out}/valve_verified_history.png", dpi=200)
    plt.close(fig)

    snap = f"{R}/snapshots.npz"
    if not os.path.exists(snap):
        return
    s = np.load(snap)
    times = s["times"]
    fig, ax = plt.subplots(len(times), 1, figsize=(9, 8.5), sharex=True)
    vmax = max(np.max(s[f"speed_{k}"]) for k in range(len(times)))
    for k, a in enumerate(ax):
        x = s["fluid_x"]
        im = a.tripcolor(x[:, 0], x[:, 1], s[f"speed_{k}"], shading="gouraud", vmin=0, vmax=vmax)
        sx = s[f"solid_{k}"]
        a.plot(sx[:, 0], sx[:, 1], ".", color="tab:red", ms=0.6)
        a.set_title(f"$t={times[k]:.3f}$ s", fontsize=9, loc="left")
        a.set_aspect("equal")
        a.grid(False)
        a.set_ylabel("$y$ (cm)")
    ax[-1].set_xlabel("$x$ (cm)")
    fig.colorbar(im, ax=ax, label="Fluid speed (cm/s)", shrink=0.6)
    fig.savefig(f"{out}/valve_verified_snapshots.png", dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------------- sphere (App. C)
def sphere(runs, out):
    R = os.path.join(runs, "sphere")
    d = np.genfromtxt(f"{R}/monitor.csv", delimiter=",", names=True)
    t = np.concatenate([[0.0], d["time_s"]])
    vol = np.concatenate([[d["volume"][0]], d["volume"]])
    v0 = 4.0 / 3.0 * np.pi * 0.2 ** 3 if not os.path.exists(f"{R}/volume0.txt") else float(open(f"{R}/volume0.txt").read())
    jmin = np.concatenate([[1.0], d["J_min"]])
    jmax = np.concatenate([[1.0], d["J_max"]])
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].plot(t, 100 * (vol / vol[0] - 1), color="tab:orange")
    ax[0].axhline(0, color="0.5", lw=0.8)
    ax[0].set_title("(a) Relative structural volume change")
    ax[0].set_xlabel("Time")
    ax[0].set_ylabel("Volume change (%)")
    ax[1].fill_between(t, jmin, jmax, color="teal", alpha=0.12)
    ax[1].plot(t, jmin, color="teal", label=r"$J_{\min}$")
    ax[1].plot(t, jmax, color="tab:orange", label=r"$J_{\max}$")
    ax[1].axhline(1, color="0.5", ls="--", lw=0.8)
    ax[1].set_title("(b) Structural Jacobian extrema")
    ax[1].set_xlabel("Time")
    ax[1].set_ylabel(r"$J=\det F$")
    ax[1].legend(ncol=2, loc="upper left")
    fig.tight_layout()
    fig.savefig(f"{out}/sphere_volume_jacobian.png", dpi=200)
    plt.close(fig)
    del v0

    # mean material trajectory: vertices of the saved P1 positions weighted by a quarter of the
    # reference volume of each tetrahedron (mean_position.csv, written from solid_force.h5)
    m = np.genfromtxt(f"{R}/mean_position.csv", delimiter=",", names=True)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
    ax[0].plot(m["x1"], m["x2"], color="teal")
    for tt in (0.0, 2.001, 5.001, 10.0):
        i = int(np.argmin(np.abs(m["t"] - tt)))
        ax[0].plot(m["x1"][i], m["x2"][i], "o", color="tab:orange")
        ax[0].annotate(f"t = {tt:g}", (m["x1"][i], m["x2"][i]), textcoords="offset points", xytext=(8, -12))
    ax[0].set_xlim(0.15, 0.85)
    ax[0].set_ylim(0.4, 1.0)
    ax[0].set_title("(a) Mean material trajectory")
    ax[0].set_xlabel(r"$\overline{x}_1$")
    ax[0].set_ylabel(r"$\overline{x}_2$")
    for k, c in zip(("x1", "x2", "x3"), ("tab:orange", "teal", "slategray")):
        ax[1].plot(m["t"], m[k], color=c, label=r"$\overline{x}_%s$" % k[1])
    ax[1].set_ylim(0.15, 1.0)
    ax[1].set_title("(b) Position components")
    ax[1].set_xlabel("Time")
    ax[1].set_ylabel("Mean material position")
    ax[1].legend(ncol=3, loc="lower center")
    fig.tight_layout()
    fig.savefig(f"{out}/sphere_transport.png", dpi=200)
    plt.close(fig)


def sphere_points(runs, out):
    """Trajectories of material points (centre node and surface nodes) of the sphere, from the P1
    positions saved every 0.05 s in sphere/solid_force.h5 (replaces the mean-position figure)."""
    import h5py
    g = h5py.File(os.path.join(runs, "sphere/solid_force.h5"))["Function/solid_coords_io"]
    ks = sorted(g.keys(), key=lambda k: float(k.replace("_", ".")))
    t = np.array([float(k.replace("_", ".")) for k in ks])
    X = np.array([g[k][()] for k in ks])
    pts = {"centre": [0.6, 0.5, 0.5], "top": [0.6, 0.7, 0.5], "right": [0.8, 0.5, 0.5], "front": [0.6, 0.5, 0.7]}
    idx = {k: int(np.argmin(np.linalg.norm(X[0] - np.array(v), axis=1))) for k, v in pts.items()}
    sty = {"centre": ("k", "-"), "top": ("tab:orange", "--"), "right": ("teal", "--"), "front": ("slategray", ":")}
    lab = {"centre": "centre", "top": "surface point $(0.6,0.7,0.5)$", "right": "surface point $(0.8,0.5,0.5)$",
           "front": "surface point $(0.6,0.5,0.7)$"}
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.0))
    for k in ("centre", "top", "right"):
        c, ls = sty[k]
        ax[0].plot(X[:, idx[k], 0], X[:, idx[k], 1], ls, color=c, lw=1.2, label=lab[k])
        for tt, m in ((0.0, "o"), (2.0, "s"), (5.0, "^"), (10.0, "D")):
            i = int(np.argmin(np.abs(t - tt)))
            ax[0].plot(X[i, idx[k], 0], X[i, idx[k], 1], m, color=c, ms=4.5, mfc="w" if k != "centre" else c)
    for tt, m in ((0.0, "o"), (2.0, "s"), (5.0, "^"), (10.0, "D")):
        ax[0].plot([], [], m, color="0.3", ms=4.5, label=f"$t={tt:g}$")
    ax[0].set_xlim(0.0, 1.0); ax[0].set_ylim(0.12, 1.0); ax[0].set_aspect("equal")
    ax[0].set_title("(a) Trajectories in the $(x_1,x_2)$ plane")
    ax[0].set_xlabel("$x_1$"); ax[0].set_ylabel("$x_2$")
    ax[0].legend(fontsize=7, ncol=2, loc="lower center")
    i = idx["centre"]
    for j, c in zip(range(3), ("tab:orange", "teal", "slategray")):
        ax[1].plot(t, X[:, i, j], color=c, label=r"$x_%d$ of centre" % (j + 1))
    ax[1].plot(t, X[:, idx["front"], 2] - 0.2, ":", color="slategray", label=r"$x_3-0.2$ of surface point $(0.6,0.5,0.7)$")
    ax[1].set_ylim(0.15, 1.0)
    ax[1].set_title("(b) Centre position components")
    ax[1].set_xlabel("Time"); ax[1].set_ylabel("Position")
    ax[1].legend(fontsize=7, ncol=2, loc="lower center")
    fig.tight_layout()
    fig.savefig(f"{out}/sphere_transport.png", dpi=200)
    plt.close(fig)
    c = X[:, i]
    k = int(np.argmax(c[:, 1]))
    print("ref nodes", {n: X[0, j].round(4).tolist() for n, j in idx.items()})
    print("centre: max x2 %.4f at t=%.3f; final (%.4f, %.4f, %.4f); max |x3-0.5| %.2e" % (
        c[k, 1], t[k], *c[-1], np.abs(c[:, 2] - 0.5).max()))
    for n in ("top", "right", "front"):
        print(n, "final", X[-1, idx[n]].round(4), "dist to centre: t0 %.4f final %.4f min %.4f max %.4f" % (
            *[np.linalg.norm(X[q, idx[n]] - X[q, i]) for q in (0, -1)],
            np.linalg.norm(X[:, idx[n]] - c, axis=1).min(), np.linalg.norm(X[:, idx[n]] - c, axis=1).max()))


def side_by_side(paper_dir, out, names):
    """paper figure (left) | rerun figure (right), for visual comparison."""
    import matplotlib.image as mpimg
    os.makedirs(f"{out}/compare", exist_ok=True)
    for n in names:
        a, b = f"{paper_dir}/{n}", f"{out}/{n}"
        if not (os.path.exists(a) and os.path.exists(b)):
            continue
        ia, ib = mpimg.imread(a), mpimg.imread(b)
        fig, ax = plt.subplots(1, 2, figsize=(16, 16 * max(ia.shape[0] / ia.shape[1], ib.shape[0] / ib.shape[1]) / 2 + 0.6))
        for x, im, title in [(ax[0], ia, "paper"), (ax[1], ib, "rerun (paper-reproduce branch)")]:
            x.imshow(im)
            x.set_title(title)
            x.axis("off")
        fig.tight_layout()
        fig.savefig(f"{out}/compare/{n}", dpi=110)
        plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--paper-figures", help="manuscript figures/ directory, for side-by-side PNGs")
    ap.add_argument("what", nargs="*", default=["annulus", "disk", "cook", "valve", "sphere", "sphere_points"])
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for w in a.what:
        globals()[w](a.runs, a.out)
        print("done", w)
    if a.paper_figures:
        side_by_side(a.paper_figures, a.out, sorted(os.path.basename(p) for p in glob.glob(f"{a.out}/*.png")))
