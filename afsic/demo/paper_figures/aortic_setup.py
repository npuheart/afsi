"""Setup figure for the 3D aortic valve (Section 4.7) from the paper mesh.
python aortic_setup.py <mesh_paper dir> <out.png>
Mesh frame: vessel axis (0,0), z in [-4, 14.2]; the computational frame adds (2, 2, 4)."""
import sys
import numpy as np
import meshio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

d, out = sys.argv[1], sys.argv[2]
SH = np.array([2.0, 2.0, 4.0])
R_IN = 1.1498196226579327
plt.rcParams.update({"font.size": 9, "font.family": "serif", "mathtext.fontset": "cm"})


def boundary(P, T):
    """boundary triangles of a tet mesh, oriented outward; returns (tri, owner cell)."""
    F = np.concatenate([T[:, [1, 2, 3]], T[:, [0, 3, 2]], T[:, [0, 1, 3]], T[:, [0, 2, 1]]])
    opp = np.concatenate([T[:, 0], T[:, 1], T[:, 2], T[:, 3]])
    cell = np.tile(np.arange(len(T)), 4)
    key = np.sort(F, axis=1)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    b = cnt[inv.ravel()] == 1
    F, opp, cell = F[b], opp[b], cell[b]
    n = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    flip = np.einsum("ij,ij->i", n, P[opp] - P[F[:, 0]]) > 0
    F[flip] = F[flip][:, [0, 2, 1]]
    return F, cell


def plane_cut(P, F, axis=1, c=0.0):
    tri = P[F]
    s = tri[:, :, axis] - c
    hit = (s.min(1) < 0) & (s.max(1) > 0)
    segs = []
    for T, f in zip(tri[hit], s[hit]):
        pts = [T[i] + f[i] / (f[i] - f[j]) * (T[j] - T[i]) for i, j in ((0, 1), (1, 2), (2, 0)) if f[i] * f[j] < 0]
        if len(pts) == 2:
            segs.append(pts)
    return np.array(segs)


wm = meshio.read(f"{d}/wall.xdmf"); Pw, Tw = wm.points, wm.cells_dict["tetra"]
vm = meshio.read(f"{d}/valve.xdmf"); Pv, Tv = vm.points, vm.cells_dict["tetra"]
part = np.load(f"{d}/valve_part.npy")
Fw, _ = boundary(Pw, Tw)
Fv, cv = boundary(Pv, Tv)
cen = Pv[Tv].mean(1)
ang = np.degrees(np.arctan2(cen[:, 1], cen[:, 0]))
leaf = np.select([abs(ang) < 60, ang >= 60], [0, 1], 2)          # leaflets centred at 0, +120, -120 deg
cols = np.array([[0.84, 0.15, 0.16], [0.17, 0.63, 0.17], [0.12, 0.47, 0.71]])

fig = plt.figure(figsize=(10.5, 7.2))
gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1], width_ratios=[1.25, 1])

# (a) 3D cutaway: wall half x<0 (inner surface), leaflets
ax = fig.add_subplot(gs[0, 0], projection="3d")
wc = Pw[Fw].mean(1)
nw = np.cross(Pw[Fw[:, 1]] - Pw[Fw[:, 0]], Pw[Fw[:, 2]] - Pw[Fw[:, 0]])
rhat = np.c_[wc[:, :2], np.zeros(len(wc))]; rhat /= np.linalg.norm(rhat, axis=1, keepdims=True) + 1e-12
inner = np.einsum("ij,ij->i", nw, rhat) < 0
sel = inner & (wc[:, 2] > -1.2) & (wc[:, 2] < 3.2) & (wc[:, 1] > 0)
ax.add_collection3d(Poly3DCollection(Pw[Fw[sel]], facecolor=(0.6, 0.6, 0.6, 0.18), edgecolor="none"))
sv = Pv[Fv]
fc = cols[leaf[cv]] * np.where(part[cv] == 4, 1.0, 0.6)[:, None]
ax.add_collection3d(Poly3DCollection(sv, facecolors=fc, edgecolor="none", shade=True,
                                     lightsource=matplotlib.colors.LightSource(azdeg=225, altdeg=45)))
ax.set_xlim(-1.6, 1.6); ax.set_ylim(-1.6, 1.6); ax.set_zlim(-1.2, 3.2)
ax.set_box_aspect((3.2, 3.2, 4.4))
ax.view_init(elev=18, azim=-62)
ax.set_xlabel("$x$ (cm)", labelpad=-6); ax.set_ylabel("$y$ (cm)", labelpad=-6); ax.set_zlabel("$z$ (cm)", labelpad=-6)
ax.tick_params(pad=-3, labelsize=7)
ax.set_title("(a) leaflets in the aortic root (half of the wall removed)", fontsize=9)

# (b) axial view from the outlet
ax = fig.add_subplot(gs[0, 1])
for k in range(3):
    m = leaf[cv] == k
    up = np.cross(sv[m][:, 1] - sv[m][:, 0], sv[m][:, 2] - sv[m][:, 0])[:, 2] > 0
    ax.add_collection(PolyCollection(sv[m][up][:, :, :2], facecolors=cols[k], edgecolor="none", alpha=0.85))
th = np.linspace(0, 2 * np.pi, 200)
ring = (wc[:, 2] > 0.9) & (wc[:, 2] < 1.1) & inner
r_stj = np.median(np.linalg.norm(wc[ring, :2], axis=1))
ax.plot(R_IN * np.cos(th), R_IN * np.sin(th), "k--", lw=0.8, label=f"inlet patch, $r={R_IN:.3f}$ cm")
ax.add_collection(LineCollection(plane_cut(Pw, Fw[inner], axis=2, c=0.3)[:, :, :2], colors="0.4", lw=0.8))
ax.plot([], [], color="0.4", lw=0.8, label="wall at $z_{\\mathrm{mesh}}=0.3$ cm")
ax.set_aspect("equal"); ax.set_xlim(-1.9, 1.9); ax.set_ylim(-1.9, 1.9)
ax.set_xlabel("$x-2$ (cm)"); ax.set_ylabel("$y-2$ (cm)")
ax.legend(loc="lower left", fontsize=7, framealpha=0.9)
ax.set_title("(b) leaflets viewed along the vessel axis", fontsize=9)

# (c) longitudinal section y=2 of the whole domain, z horizontal
ax = fig.add_subplot(gs[1, :])
sw, svv = plane_cut(Pw, Fw), plane_cut(Pv, Fv)
ax.add_collection(LineCollection((sw[:, :, [2, 0]] + SH[[2, 0]]), colors="0.35", lw=0.7))
ax.add_collection(LineCollection((svv[:, :, [2, 0]] + SH[[2, 0]]), colors=cols[0], lw=0.9))
ax.plot([0, 18.2, 18.2, 0, 0], [0, 0, 4, 4, 0], "k", lw=1.0)
ax.plot([0, 0], [2 - R_IN, 2 + R_IN], color="C0", lw=3)
ax.plot([18.2, 18.2], [2 - R_IN, 2 + R_IN], color="C1", lw=3)
ax.plot([0, 18.2], [2, 2], "k-.", lw=0.5)
ax.annotate(r"inlet patch: $p=p_{\mathrm{in}}(t)$", (0.1, 2 + R_IN), xytext=(0.6, 3.5), fontsize=8,
            arrowprops=dict(arrowstyle="->", lw=0.6))
ax.annotate(r"outlet patch: $p=p_{\mathrm{out}}=0$", (18.1, 2 + R_IN), xytext=(13.3, 3.5), fontsize=8,
            arrowprops=dict(arrowstyle="->", lw=0.6))
ax.text(9.1, 0.25, r"elsewhere on $\partial\Omega$: $\mathbf{u}=\mathbf{0}$", ha="center", fontsize=8)
ax.annotate("leaflet", (4.75, 2.4), xytext=(6.0, 2.35), fontsize=8, color=cols[0],
            arrowprops=dict(arrowstyle="->", lw=0.6, color=cols[0]))
ax.annotate("rigid wall (aortic root and vessel)", (10.0, 2 + 1.25), xytext=(8.0, 3.55), fontsize=8, color="0.3",
            arrowprops=dict(arrowstyle="->", lw=0.6, color="0.3"))
ax.annotate("", (0, -0.45), (18.2, -0.45), arrowprops=dict(arrowstyle="<->", lw=0.6), annotation_clip=False)
ax.text(9.1, -0.75, "18.2 cm", ha="center", fontsize=8)
ax.annotate("", (18.75, 0), (18.75, 4), arrowprops=dict(arrowstyle="<->", lw=0.6), annotation_clip=False)
ax.text(18.95, 2, "4 cm", va="center", rotation=90, fontsize=8)
ax.set_xlim(-0.3, 19.3); ax.set_ylim(-1.0, 4.2); ax.set_aspect("equal")
ax.set_xlabel("$z$ (cm)"); ax.set_ylabel("$x$ (cm)")
ax.set_title(r"(c) longitudinal section $y=2$ cm of $\Omega=[0,4]\times[0,4]\times[0,18.2]~\mathrm{cm}^3$", fontsize=9)
fig.tight_layout()
fig.savefig(out, dpi=300)
print("wall boundary tris", len(Fw), "valve", len(Fv), "drawn wall", sel.sum(), "r_stj", r_stj)
