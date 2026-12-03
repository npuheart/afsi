"""LV full-cycle figures for Section 4.6.
python3 plot_lv.py <dir with monitor.csv, config.json, mean_arrays.npz, solid_*.npz> <out dir>"""
import csv, json, sys, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

d, out = sys.argv[1], sys.argv[2]
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3,
                     "font.family": "serif", "mathtext.fontset": "cm"})

# ---------------- histories ----------------
r = list(csv.DictReader(open(os.path.join(d, "monitor.csv"))))
g = lambda k: np.array([float(x[k]) for x in r])
t, p, Ta, V = g("time_s"), g("p_endo_kPa"), g("Ta_kPa"), g("cavity_surface_mL")
drift, Jmin, Jmax = g("wall_drift_pct"), g("J_min"), g("J_max")
dmax, umax = g("max_displacement_m"), g("max_fluid_speed_component_m_s")
mmHg = 1000 / 133.322

fig, ax = plt.subplots(2, 3, figsize=(10.5, 5.6))
a = ax[0, 0]
a.plot(t, p, "C0", label=r"$p_{\mathrm{endo}}$")
a.set_ylabel(r"$p_{\mathrm{endo}}$ (kPa)", color="C0")
a2 = a.twinx(); a2.grid(False)
a2.plot(t, Ta, "C3--", label=r"$T_a$")
a2.set_ylabel(r"$T_a$ (kPa)", color="C3")
a.set_title("(a) prescribed loads")
a = ax[0, 1]
a.plot(t, V, "k"); a.set_ylabel(r"$V_c$ (mL)"); a.set_title("(b) cavity volume")
a = ax[0, 2]
sc = a.scatter(V, p * mmHg, c=t, s=2, cmap="viridis")
a.set_xlabel(r"$V_c$ (mL)"); a.set_ylabel(r"$p_{\mathrm{endo}}$ (mmHg)")
a.set_title("(c) pressure--volume path")
cb = fig.colorbar(sc, ax=a, pad=0.02); cb.set_label(r"$t$ (s)")
a = ax[1, 0]
a.plot(t, drift, "k"); a.set_ylabel("wall volume change (%)"); a.set_title("(d) wall volume")
a = ax[1, 1]
a.plot(t, Jmin, "C0", label=r"$\min J$"); a.plot(t, Jmax, "C3", label=r"$\max J$")
a.axhline(1, color="0.5", lw=0.6); a.legend(loc="lower left"); a.set_ylabel(r"$J$")
a.set_title("(e) sampled Jacobian extrema")
a = ax[1, 2]
a.plot(t, dmax * 1000, "k", label="max displacement (mm)")
a.plot(t, umax * 100, "C1", label=r"max $|u_i|$ (cm s$^{-1}$)")
a.set_ylim(0, 180); a.legend(loc="upper right", fontsize=7); a.set_title("(f) displacement and fluid speed")
for a in ax[1]: a.set_xlabel(r"$t$ (s)")
for a in ax[0, :2]: a.set_xlabel(r"$t$ (s)")
for a in ax.ravel():
    if a is not ax[0, 2]:
        a.axvspan(0.5, 0.8, color="C3", alpha=0.06, lw=0)
fig.tight_layout()
fig.savefig(os.path.join(out, "realheart_history.png"), dpi=300)

# ---------------- longitudinal sections ----------------
cfg = json.load(open(os.path.join(d, "config.json")))
m = np.load(os.path.join(d, "mean_arrays.npz"))
P = m["points_cm"] * 0.01 + np.array(cfg["mesh_translation_m"])
ft, fv = m["facet_topology"], m["facet_values"].ravel()
s0 = np.load(os.path.join(d, "solid_0000000.npz"))
key = lambda X: [tuple(v) for v in np.round(X * 1e7).astype(np.int64)]
lut = {k: i for i, k in enumerate(key(s0["reference"]))}
vid = np.array([lut[k] for k in key(P)])          # mesh vertex -> P2 dof row
base_c = P[np.unique(ft[fv == 5].ravel())].mean(axis=0)
cut = base_c[2]                                     # plane x3 = basal centre, contains the long axis x1


def section(X, tag):
    tri = X[vid[ft[fv == tag]]]                     # (n,3,3)
    s = tri[:, :, 2] - cut
    segs = []
    for T, f in zip(tri, s):
        pts = []
        for i, j in ((0, 1), (1, 2), (2, 0)):
            if f[i] * f[j] < 0:
                w = f[i] / (f[i] - f[j]); pts.append(T[i] + w * (T[j] - T[i]))
        if len(pts) == 2:
            segs.append([pts[0][:2], pts[1][:2]])
    return (np.array(segs) - base_c[:2]) * 100     # cm, relative to basal centre


states = [("0008000", "end of inflation"), ("0011000", "early ejection"),
          ("0013000", "peak contraction"), ("0016000", "end of active tension")]
ref = {tag: section(s0["reference"], tag) for tag in (6, 7)}
fig, ax = plt.subplots(1, 4, figsize=(10.5, 3.3), sharex=True, sharey=True)
for a, (s, name) in zip(ax, states):
    z = np.load(os.path.join(d, f"solid_{s}.npz"))
    ts = float(z["time_s"])
    for tag in (6, 7):
        a.add_collection(LineCollection(ref[tag], colors="0.65", lw=0.6, linestyles="--"))
        a.add_collection(LineCollection(section(z["position"], tag),
                                        colors="C3" if tag == 6 else "C0", lw=1.0))
    Vi = V[np.argmin(abs(t - ts))]
    a.set_title(f"$t={ts:.2f}$ s, {name}\n$V_c={Vi:.1f}$ mL", fontsize=9)
    a.set_aspect("equal"); a.set_xlabel(r"$x_1-X_{b,1}$ (cm)")
ax[0].set_ylabel(r"$x_2-X_{b,2}$ (cm)")
ax[0].autoscale_view()
ax[0].plot([], [], "C3", label="endocardium"); ax[0].plot([], [], "C0", label="epicardium")
ax[0].plot([], [], "--", color="0.65", label="reference")
fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=8, frameon=False)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(os.path.join(out, "realheart_sections.png"), dpi=300, bbox_inches="tight")

i_ed = np.argmax(np.where(t < 0.5, V, -1)); i_es = np.argmin(np.where(t > 0.5, V, 1e9))
print("EDV %.2f mL at %.3f s, ESV %.2f mL at %.3f s, EF %.1f%%, SV %.1f mL" % (
    V[i_ed], t[i_ed], V[i_es], t[i_es], 100 * (V[i_ed] - V[i_es]) / V[i_ed], V[i_ed] - V[i_es]))
print("p_ed %.3f kPa = %.1f mmHg; peak p %.3f kPa = %.1f mmHg at %.3f" % (
    p[i_ed], p[i_ed] * mmHg, p.max(), p.max() * mmHg, t[p.argmax()]))
print("drift min %.3f%% at %.3f, max %.4f%%, end %.4f%%" % (drift.min(), t[drift.argmin()], drift.max(), drift[-1]))
print("J [%.4f at %.3f, %.4f at %.3f]; end [%.4f, %.4f]" % (Jmin.min(), t[Jmin.argmin()], Jmax.max(), t[Jmax.argmax()], Jmin[-1], Jmax[-1]))
print("max disp %.2f mm at %.3f; max fluid comp %.3f m/s at %.3f" % (dmax.max() * 1e3, t[dmax.argmax()], umax.max(), t[umax.argmax()]))
pe = g("power_pairing_error"); print("power pairing max %.2e" % pe.max())
print("V end %.2f, V(0.8) %.2f" % (V[-1], V[np.argmin(abs(t - 0.8))]))
print("wall time %.1f h" % (g("seconds")[-1] / 3600))
