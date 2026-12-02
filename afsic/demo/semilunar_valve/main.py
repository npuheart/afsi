"""Semilunar (aortic) valve FSI with a rigid, tethered vessel wall.

Fluid: Cartesian box, Q2/Q1, Chorin projection. The IB kernels of IBMesh3D assume that the box starts
at the origin (the kernel is built from absolute coordinates), so the computation runs in shifted
coordinates: box [0, 2W] x [0, 2W] x [0, Z_OUT - Z_IN], solids moved by OFFSET = (W, W, -Z_IN) on
reading, vessel axis at (W, W). All output is in these shifted coordinates.
  inlet  z = Z_IN : plug inflow v = Q(t)/A e_z inside the lumen (r < r_inlet), zero outside
  outlet z = Z_OUT: p = 0, zero traction (natural)
  sides           : no-slip
Immersed solids (IBInterpolation3D, one per solid; their spread forces are summed):
  wall  : tether only, f = BETA (X_ref - x)  -> rigid vessel
  valve : compressible neo-Hookean leaflets (E, nu from the paper); the attachment extension
          (part 5), embedded in the wall, is tethered as well (VALVE_TETHER=1)

    python generate_mesh.py && python main.py                 # smoke test, H=0.2
    STEPS=200 python main.py                                  # a few hundred steps
    mpirun -n 4 python main.py
"""
import json
import os
import sys
import time

import numpy as np
from mpi4py import MPI
from petsc4py import PETSc

import dolfinx
from dolfinx import log
from dolfinx.fem import (Function, functionspace, dirichletbc, locate_dofs_geometrical, locate_dofs_topological, form)
from dolfinx.fem.petsc import create_vector, assemble_vector
from dolfinx.io import XDMFFile
from dolfinx.mesh import CellType, GhostMode, locate_entities_boundary
from basix.ufl import element
from ufl import as_vector, TestFunction, SpatialCoordinate, grad, inner, dx, variable, det, tr, ln, diff

from afsic import ChorinSolver, IBMesh3D, IBInterpolation3D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import configuration as cfg          # noqa: E402

comm = MPI.COMM_WORLD
rank = comm.rank
with open(os.path.join(cfg.MESH_DIR, "meta.json")) as f:
    meta = json.load(f)
R_IN = meta["r_inlet"]
A_IN = np.pi * R_IN ** 2
OUT = cfg.output_path()
W = cfg.HALF_WIDTH
L = cfg.Z_OUT - cfg.Z_IN
OFFSET = np.array([W, W, -cfg.Z_IN])

# =================================================================================================
# fluid
# =================================================================================================
mesh = dolfinx.mesh.create_box(comm, ((0.0, 0.0, 0.0), (2 * W, 2 * W, L)), (cfg.NX, cfg.NY, cfg.NZ),
                               cell_type=CellType.hexahedron, ghost_mode=GhostMode.shared_facet)
gdim, fdim = 3, 2
V = functionspace(mesh, element("Lagrange", mesh.topology.cell_name(), cfg.VELOCITY_ORDER, shape=(gdim,)))
Q = functionspace(mesh, element("Lagrange", mesh.topology.cell_name(), cfg.PRESSURE_ORDER))
V_io = functionspace(mesh, element("Lagrange", mesh.topology.cell_name(), 1, shape=(gdim,)))

f_in = locate_entities_boundary(mesh, fdim, lambda x: np.isclose(x[2], 0.0))
f_out = locate_entities_boundary(mesh, fdim, lambda x: np.isclose(x[2], L))
f_side = locate_entities_boundary(mesh, fdim, lambda x: np.isclose(x[0], 0.0) | np.isclose(x[0], 2 * W)
                                  | np.isclose(x[1], 0.0) | np.isclose(x[1], 2 * W))

def in_lumen(x):
    return np.hypot(x[0] - W, x[1] - W) < R_IN


u_zero = np.zeros(gdim, dtype=PETSc.ScalarType)
bcu = [dirichletbc(u_zero, locate_dofs_topological(V, fdim, f_side), V)]
if cfg.P_AMPLITUDE_MMHG is None:
    u_in = Function(V)
    u_in.interpolate(lambda x: np.vstack([0 * x[0], 0 * x[0], in_lumen(x).astype(float)]))
    plug = u_in.x.array.copy()
    bcu.append(dirichletbc(u_in, locate_dofs_topological(V, fdim, f_in)))
    bcp = [dirichletbc(PETSc.ScalarType(0.0), locate_dofs_topological(Q, fdim, f_out), Q)]
else:
    # Open the two lumen discs; the exterior portions of the end planes are walls.
    closed_ends = locate_dofs_geometrical(
        V, lambda x: (np.isclose(x[2], 0.0) | np.isclose(x[2], L)) & ~in_lumen(x))
    bcu.append(dirichletbc(u_zero, closed_ends, V))
    p_in = dolfinx.fem.Constant(mesh, PETSc.ScalarType(0.0))
    bcp = [
        dirichletbc(p_in, locate_dofs_geometrical(Q, lambda x: np.isclose(x[2], 0.0) & in_lumen(x)), Q),
        dirichletbc(PETSc.ScalarType(0.0),
                    locate_dofs_geometrical(Q, lambda x: np.isclose(x[2], L) & in_lumen(x)), Q),
    ]
fe_transfer_enabled = os.environ.get("FE_WEIGHTED_TRANSFER", "0") == "1"
coupling_midpoint = os.environ.get("COUPLING_MIDPOINT", "0") == "1"
if coupling_midpoint and not cfg.FIXED_BRINKMAN_WALL:
    raise RuntimeError("COUPLING_MIDPOINT currently supports the fixed-wall valve case only")
# The unweighted dual transfer was first validated in serial only. ALLOW_PARALLEL_DUAL=1 permits MPI;
# the work-identity check below (relative error <= 1e-10) must still pass on every run.
if cfg.IB_DIRECT_LOAD and comm.size != 1 and not fe_transfer_enabled \
        and os.environ.get("ALLOW_PARALLEL_DUAL", "0") != "1":
    raise RuntimeError("Dual transfer validated for serial runs only; set ALLOW_PARALLEL_DUAL=1 to run under MPI")
ns = ChorinSolver(V, Q, bcu, bcp, cfg.DT, cfg.RHO, cfg.MU,
                  ib_body_force=not cfg.IB_DIRECT_LOAD,
                  incremental_pressure=bool(cfg.INCREMENTAL_PRESSURE),
                  convection_scale=cfg.CONVECTION_SCALE, skew_convection=bool(cfg.SKEW_CONVECTION),
                  check_convergence=True)
ib_cell_volume = ((2 * W / (cfg.NX * cfg.VELOCITY_ORDER))
                  * (2 * W / (cfg.NY * cfg.VELOCITY_ORDER))
                  * (L / (cfg.NZ * cfg.VELOCITY_ORDER)))
dual_load = Function(V) if cfg.IB_DIRECT_LOAD else None
if dual_load is not None:
    ns.ib_load = dual_load.x.petsc_vec

fe_mass = None
if fe_transfer_enabled:
    if not cfg.IB_DIRECT_LOAD:
        raise RuntimeError("FE_WEIGHTED_TRANSFER requires IB_DIRECT_LOAD=1")
    from fe_transfer import FEMassAction, FEWeightedTransfer
    fe_mass = FEMassAction(V, ib_cell_volume)
    if rank == 0:
        print("Experimental FE-weighted normalized paired valve transfer enabled", flush=True)

# =================================================================================================
# immersed solids
# =================================================================================================
def read_solid(name):
    with XDMFFile(comm, os.path.join(cfg.MESH_DIR, name), "r") as fx:
        s = fx.read_mesh(name="Grid")
    s.geometry.x[:] += OFFSET                               # into the shifted frame (see above)
    Vs = functionspace(s, element("Lagrange", s.topology.cell_name(), cfg.FORCE_ORDER, shape=(gdim,)))
    return s, Vs


class Solid:
    def __init__(self, name, ibmesh):
        self.mesh, self.V = read_solid(name)
        self.x = Function(self.V, name="position")          # current position
        self.x.interpolate(lambda X: np.vstack([X[0], X[1], X[2]]))
        self.x_ref = self.x.x.array.copy()
        self.v = Function(self.V)
        self.force = Function(self.V, name="force")
        self.b = create_vector(self.V)
        self.ib = IBInterpolation3D(ibmesh)
        if fe_mass is not None and name == "valve.xdmf":
            self.ib = FEWeightedTransfer(self.ib, fe_mass, self.V)
        self.ib.evaluate_current_points(self.x._cpp_object)
        self.f_fluid = Function(V)

    def set_form(self, L):
        self.L = form(L)

    def advance_from(self, velocity, dt, origin=None):
        # Interpolate at the currently registered IB position, then set the
        # new position relative to the supplied beginning-of-step state.
        self.ib.fluid_to_solid(velocity._cpp_object, self.v._cpp_object)
        self.v.x.scatter_forward()
        if origin is None:
            self.x.x.array[:] += self.v.x.array * dt
        else:
            self.x.x.array[:] = origin + self.v.x.array * dt
        self.x.x.scatter_forward()
        self.ib.evaluate_current_points(self.x._cpp_object)
        with self.b.localForm() as loc:
            loc.set(0)
        assemble_vector(self.b, self.L)
        self.b.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
        with self.b.getBuffer() as arr:
            self.force.x.array[:len(arr)] = arr[:]
        self.force.x.scatter_forward()
        self.ib.solid_to_fluid(self.f_fluid._cpp_object, self.force._cpp_object)
        self.f_fluid.x.scatter_forward()

    def advance(self):
        self.advance_from(ns.u_, cfg.DT)

    def max_disp(self):
        d = np.abs(self.x.x.array - self.x_ref).reshape(-1, 3)
        local = np.linalg.norm(d, axis=1).max() if len(d) else 0.0
        return comm.allreduce(local, op=MPI.MAX)


ibmesh = IBMesh3D(0.0, 2 * W, 0.0, 2 * W, 0.0, L, cfg.NX, cfg.NY, cfg.NZ, cfg.VELOCITY_ORDER)
coords_bg = Function(V)
coords_bg.interpolate(lambda x: np.vstack([x[0], x[1], x[2]]))
ibmesh.build_map(coords_bg._cpp_object)

# wall: tether only
wall = Solid("wall.xdmf", ibmesh)
Xw = SpatialCoordinate(wall.mesh)
wall.set_form(-cfg.BETA * inner(wall.x - Xw, TestFunction(wall.V)) * dx(domain=wall.mesh))

# valve: compressible neo-Hookean (psi = mu/2 (I1-3) - mu ln J + lam/2 (ln J)^2) + tether on part 5
valve = Solid("valve.xdmf", ibmesh)
part_file = np.load(os.path.join(cfg.MESH_DIR, "valve_part.npy"))
tdim = valve.mesh.topology.dim
n_local = valve.mesh.topology.index_map(tdim).size_local + valve.mesh.topology.index_map(tdim).num_ghosts
part_local = part_file[np.asarray(valve.mesh.topology.original_cell_index)[:n_local]]
DG0 = functionspace(valve.mesh, ("DG", 0))
chi_ext = Function(DG0)
chi_ext.x.array[:] = (part_local == 5).astype(float) * (1.0 if cfg.VALVE_TETHER and not cfg.FIXED_BRINKMAN_WALL else 0.0)
mu_s = cfg.E_LEAFLET / (2 * (1 + cfg.NU_LEAFLET))
lam_s = cfg.E_LEAFLET * cfg.NU_LEAFLET / ((1 + cfg.NU_LEAFLET) * (1 - 2 * cfg.NU_LEAFLET))
F = variable(grad(valve.x))
J = det(F)
psi = mu_s / 2 * (tr(F.T * F) - 3) - mu_s * ln(J) + lam_s / 2 * ln(J) ** 2
P = diff(psi, F)
Xv = SpatialCoordinate(valve.mesh)
dv = TestFunction(valve.V)
dxv = dx(domain=valve.mesh)
valve.set_form(-inner(P, grad(dv)) * dxv - cfg.BETA * chi_ext * inner(valve.x - Xv, dv) * dxv)

if cfg.FIXED_BRINKMAN_WALL:
    # Spread reference wall volume with the same IB kernel used for forces.
    wall.set_form(inner(as_vector((1., 1., 1.)), TestFunction(wall.V)) * dx(domain=wall.mesh))
    wall.advance()  # fluid is initially zero, so the reference wall remains fixed
    mask_space = functionspace(mesh, element("Lagrange", mesh.topology.cell_name(), cfg.VELOCITY_ORDER))
    wall_mask = Function(mask_space, name="wall_mask")
    scalar_coords = mask_space.tabulate_dof_coordinates()
    vector_coords = V.tabulate_dof_coordinates()
    if not np.allclose(scalar_coords, vector_coords):
        raise RuntimeError("Scalar/vector Q2 dof ordering differs")
    wall_fraction = wall.f_fluid.x.array.reshape(-1, 3).mean(axis=1)
    wall_mask.x.array[:] = (wall_fraction >= cfg.BRINKMAN_LEVEL).astype(float)
    wall_mask.x.scatter_forward()
    active = comm.allreduce(int(np.count_nonzero(wall_mask.x.array[:mask_space.dofmap.index_map.size_local])), op=MPI.SUM)
    if active == 0:
        raise RuntimeError("Brinkman wall mask is empty")
    ns.set_brinkman_penalty(wall_mask, cfg.BRINKMAN_RATE)
    wall.force.x.array[:] = 0.
    wall.f_fluid.x.array[:] = 0.
    if rank == 0:
        print(f"Fixed Brinkman wall: active Q2 nodes={active}, rate={cfg.BRINKMAN_RATE}, peak fraction={wall_fraction.max():.4g}", flush=True)

if cfg.IB_DIRECT_LOAD:
    # Test the actual interpolation/spreading pair, including anisotropic spacing.
    test_u, test_interp, test_force, test_spread = Function(V), Function(valve.V), Function(valve.V), Function(V)
    test_u.interpolate(lambda x: np.vstack((np.sin(0.7*x[0])+0.2*x[2],
                                          np.cos(0.9*x[1])-0.1*x[0],
                                          np.sin(0.4*x[2])+0.3*x[1])))
    test_force.interpolate(lambda x: np.vstack((np.cos(x[1])+0.5,
                                              np.sin(x[2])+0.7,
                                              np.cos(x[0])+0.2)))
    valve.ib.fluid_to_solid(test_u._cpp_object, test_interp._cpp_object)
    valve.ib.solid_to_fluid(test_spread._cpp_object, test_force._cpp_object)
    nf = V.dofmap.index_map.size_local * V.dofmap.index_map_bs
    nv = valve.V.dofmap.index_map.size_local * valve.V.dofmap.index_map_bs
    fluid_work = comm.allreduce(ib_cell_volume * np.dot(test_u.x.array[:nf], test_spread.x.array[:nf]), op=MPI.SUM)
    solid_work = comm.allreduce(np.dot(test_interp.x.array[:nv], test_force.x.array[:nv]), op=MPI.SUM)
    work_error = abs(fluid_work-solid_work) / max(abs(fluid_work), abs(solid_work), 1.e-30)
    if rank == 0:
        print(f"Dual-transfer work check: fluid={fluid_work:.16g}, solid={solid_work:.16g}, relative error={work_error:.3e}", flush=True)
    if work_error > 1.e-10:
        raise RuntimeError("Dual transfer failed the work identity")
    print(f"Dual load enabled: IB cell volume={ib_cell_volume:.16g}", flush=True)

# coupling self-check: a uniform fluid velocity must reach (almost) every solid point; points whose
# kernel leaves the grid (end planes) get a partial weight
_u1 = Function(V)
_u1.interpolate(lambda x: np.vstack([1.0 + 0 * x[0], 0 * x[0], 0 * x[0]]))
for _name, _s in (("wall", wall), ("valve", valve)):
    _s.ib.fluid_to_solid(_u1._cpp_object, _s.v._cpp_object)
    _n = _s.V.dofmap.index_map.size_local                       # owned nodes only (ghosts are not written)
    _ok = np.isclose(_s.v.x.array.reshape(-1, 3)[:_n, 0], 1.0)
    _frac = comm.allreduce(int(_ok.sum()), op=MPI.SUM) / comm.allreduce(len(_ok), op=MPI.SUM)
    if rank == 0:
        print(f"coupling check: {_name}: {_frac * 100:.1f}% of points interpolate a uniform field exactly", flush=True)
    assert _frac > 0.95, f"IB coupling check failed for the {_name} ({_frac:.3f}); is the box at the origin?"
    _s.v.x.array[:] = 0.0

# =================================================================================================
# diagnostics
# =================================================================================================
# =================================================================================================
# checkpoint / restart and readable snapshots (same scheme as demo_444 and av2d: atomic .npz)
# =================================================================================================
def gather(f):
    """Owned values of f on every rank -> the full array (global dof order) on rank 0."""
    imap, bs = f.function_space.dofmap.index_map, f.function_space.dofmap.index_map_bs
    n = imap.size_local
    gi = imap.local_to_global(np.arange(n, dtype=np.int32))
    parts = comm.gather((gi, f.x.array[:n * bs].reshape(n, bs).copy()), root=0)
    if rank != 0:
        return None
    full = np.zeros((imap.size_global, bs))
    for g, v in parts:
        full[g] = v
    return full


def scatter(f, full):
    """Inverse of gather(): set the owned values of f from the full array, update ghosts."""
    full = comm.bcast(full, root=0)
    imap, bs = f.function_space.dofmap.index_map, f.function_space.dofmap.index_map_bs
    n = imap.size_local
    gi = imap.local_to_global(np.arange(n, dtype=np.int32))
    f.x.array[:n * bs] = full[gi].ravel()
    f.x.scatter_forward()


def dof_coords(Vsp):
    """Coordinates of the owned dofs of a scalar/vector P1 space, gathered like gather()."""
    imap = Vsp.dofmap.index_map
    n = imap.size_local
    gi = imap.local_to_global(np.arange(n, dtype=np.int32))
    parts = comm.gather((gi, Vsp.tabulate_dof_coordinates()[:n].copy()), root=0)
    if rank != 0:
        return None
    full = np.zeros((imap.size_global, 3))
    for g, v in parts:
        full[g] = v
    return full


STATE = {"u": ns.u_, "u_n": ns.u_n, "p": ns.p_, "f": ns.f, "wall_x": wall.x, "valve_x": valve.x}
CKPT = OUT + "checkpoint.npz"


def save_checkpoint(step):
    data = {k: gather(v) for k, v in STATE.items()}
    if rank == 0:
        with open(OUT + "checkpoint.tmp", "wb") as fh:
            np.savez(fh, step=step, nprocs=comm.size, h=cfg.H, dt=cfg.DT, **data)
        os.replace(OUT + "checkpoint.tmp", CKPT)


start = 0
if os.environ.get("RESUME", "0") == "1" and os.path.exists(CKPT):
    ck = np.load(CKPT) if rank == 0 else None
    meta_ck = comm.bcast((int(ck["step"]), int(ck["nprocs"]), float(ck["h"]), float(ck["dt"])) if rank == 0 else None, root=0)
    if meta_ck[1:] != (comm.size, cfg.H, cfg.DT):
        raise RuntimeError(f"checkpoint was written with (nprocs, H, DT) = {meta_ck[1:]}, "
                           f"this run has {(comm.size, cfg.H, cfg.DT)}")
    for k, v in STATE.items():
        scatter(v, ck[k] if rank == 0 else None)
    ns.p_n.x.array[:] = ns.p_.x.array
    ns.p_n.x.scatter_forward()
    for sld in (wall, valve):
        sld.ib.evaluate_current_points(sld.x._cpp_object)
    start = meta_ck[0]
    if rank == 0:
        print(f"resumed from {CKPT} at step {start} (t = {start * cfg.DT:.4f} s)", flush=True)

if dual_load is not None:
    dual_load.x.array[:] = ib_cell_volume * ns.f.x.array
    dual_load.x.scatter_forward()

suffix = f"_from{start:06d}" if start else ""
u_io = Function(V_io, name="velocity")
fu = XDMFFile(comm, OUT + f"velocity{suffix}.xdmf", "w")
fu.write_mesh(mesh)
fp = XDMFFile(comm, OUT + f"pressure{suffix}.xdmf", "w")
fp.write_mesh(mesh)
fw = XDMFFile(comm, OUT + f"wall{suffix}.xdmf", "w")
fw.write_mesh(wall.mesh)
fv = XDMFFile(comm, OUT + f"valve{suffix}.xdmf", "w")
fv.write_mesh(valve.mesh)
Vw_io = functionspace(wall.mesh, element("Lagrange", wall.mesh.topology.cell_name(), 1, shape=(gdim,)))
Vv_io = functionspace(valve.mesh, element("Lagrange", valve.mesh.topology.cell_name(), 1, shape=(gdim,)))
dw_io, dv_io = Function(Vw_io, name="displacement"), Function(Vv_io, name="displacement")
disp_w, disp_v = Function(wall.V), Function(valve.V)
Q_io = functionspace(mesh, element("Lagrange", mesh.topology.cell_name(), 1))
p_io = Function(Q_io)
SNAP_XYZ = {"fluid": dof_coords(V_io), "fluid_p": dof_coords(Q_io), "wall": dof_coords(Vw_io), "valve": dof_coords(Vv_io)}

native_q2_snapshots = os.environ.get("NATIVE_Q2_SNAPSHOTS", "0") == "1"
if native_q2_snapshots:
    SNAP_XYZ["fluid_q2"] = dof_coords(V)

def save_snapshot(step, t):
    """Readable at any time: points + values of velocity, pressure and both solids' displacement."""
    u_io.interpolate(ns.u_)
    p_io.interpolate(ns.p_)
    d = {"u": gather(u_io), "p": gather(p_io), "wall_d": gather(dw_io), "valve_d": gather(dv_io)}
    if native_q2_snapshots:
        d.update(u_q2=gather(ns.u_), fluid_q2_xyz=SNAP_XYZ["fluid_q2"])
    if rank == 0:
        with open(OUT + "snapshot.tmp", "wb") as fh:
            np.savez(fh, step=step, t=t, fluid_xyz=SNAP_XYZ["fluid"], fluid_p_xyz=SNAP_XYZ["fluid_p"], wall_xyz=SNAP_XYZ["wall"],
                     valve_xyz=SNAP_XYZ["valve"], **d)
        os.replace(OUT + "snapshot.tmp", OUT + f"snapshot_{step:06d}.npz")

hist = open(OUT + "history.csv", "a" if start else "w") if rank == 0 else None
if rank == 0:
    if not start:
        hist.write("step,t,Q_target,max_u,max_p,wall_max_disp,valve_max_disp,wall_force_norm,valve_force_norm,min_J,wall_grid_max_u\n")
    print(f"Incremental pressure correction={bool(cfg.INCREMENTAL_PRESSURE)}, convection scale={cfg.CONVECTION_SCALE}, skew={bool(cfg.SKEW_CONVECTION)}", flush=True)
    print(f"semilunar valve: grid {cfg.NX}x{cfg.NY}x{cfg.NZ} (h={cfg.H}), dt={cfg.DT}, steps={cfg.NSTEPS}, "
          f"wall {meta['wall_tets']} tets, valve {meta['valve_tets']} tets, r_in={R_IN:.4f}, out={OUT}", flush=True)

j_space = functionspace(valve.mesh, ("DG", 0))
j_expr = dolfinx.fem.Expression(det(grad(valve.x)), j_space.element.interpolation_points)
j_field = Function(j_space)
log.set_log_level(log.LogLevel.WARNING)
t0 = time.time()
failed = False

def update_fluid_load():
    ns.f.x.array[:] = wall.f_fluid.x.array + valve.f_fluid.x.array
    ns.f.x.scatter_forward()
    if dual_load is not None:
        dual_load.x.array[:] = ib_cell_volume * ns.f.x.array
        dual_load.x.scatter_forward()

if rank == 0:
    print(f"Solid coupling midpoint={coupling_midpoint}", flush=True)
for step in range(start, cfg.NSTEPS):
    t = (step + 1) * cfg.DT
    if cfg.P_AMPLITUDE_MMHG is None:
        u_in.x.array[:] = plug * (cfg.q_inlet(t) / A_IN)
    else:
        p_in.value = PETSc.ScalarType(cfg.inlet_pressure(t))
    q_target = cfg.q_inlet(t) if cfg.P_AMPLITUDE_MMHG is None else float("nan")
    if coupling_midpoint:
        step_origin = valve.x.x.array.copy()
        valve.advance_from(ns.u_n, .5*cfg.DT)
        update_fluid_load()
    ns.solve_one_step()
    if not cfg.FIXED_BRINKMAN_WALL:
        wall.advance()
    if coupling_midpoint:
        valve.advance_from(ns.u_, cfg.DT, origin=step_origin)
    else:
        valve.advance()
    update_fluid_load()

    umax = comm.allreduce(np.abs(ns.u_.x.array).max() if ns.u_.x.array.size else 0.0, op=MPI.MAX)
    finite = comm.allreduce(bool(np.isfinite(ns.u_.x.array).all() and np.isfinite(ns.p_.x.array).all() and np.isfinite(valve.x.x.array).all() and np.isfinite(wall.x.x.array).all() and np.isfinite(valve.force.x.array).all()),
                            op=MPI.LAND)
    j_field.interpolate(j_expr)
    local_j = j_field.x.array[:j_space.dofmap.index_map.size_local]
    min_j = comm.allreduce(float(np.min(local_j)) if local_j.size else float("inf"), op=MPI.MIN)
    if not np.isfinite(min_j) or min_j <= 0:
        finite = False
    if step % max(int(os.environ.get("HISTORY_EVERY", max(cfg.NSTEPS // 200, 1))), 1) == 0 or step == cfg.NSTEPS - 1 or not finite:
        wd, vd = wall.max_disp(), valve.max_disp()
        wall_u = float("nan")
        if cfg.FIXED_BRINKMAN_WALL:
            velocity = ns.u_.x.array.reshape(-1, 3)
            inside = wall_mask.x.array[:len(velocity)] > 0.5
            local_wall_u = np.linalg.norm(velocity[inside], axis=1).max() if inside.any() else 0.
            wall_u = comm.allreduce(float(local_wall_u), op=MPI.MAX)
        wf = comm.allreduce(float(np.square(wall.force.x.array).sum()), op=MPI.SUM) ** 0.5
        vf = comm.allreduce(float(np.square(valve.force.x.array).sum()), op=MPI.SUM) ** 0.5
        pin = comm.allreduce(float(np.abs(ns.p_.x.array).max()) if ns.p_.x.array.size else 0.0, op=MPI.MAX)
        if rank == 0:
            hist.write(f"{step + 1},{t:.6f},{q_target:.4f},{umax:.6e},{pin:.6e},{wd:.6e},{vd:.6e},{wf:.6e},{vf:.6e},{min_j:.6e},{wall_u:.6e}\n")
            hist.flush()
            print(f"step {step + 1:6d} t={t:.4f} Q={q_target:7.2f} max|u|={umax:9.3f} max|p|={pin:10.2f} "
                  f"wall disp={wd:.2e} valve disp={vd:.2e} minJ={min_j:.4g} wall|u|={wall_u:.3g}  ({time.time() - t0:.0f}s)", flush=True)
    if not finite:
        failed = True
        if rank == 0:
            print(f"Invalid state at step {step + 1}, min J={min_j}, stopping", flush=True)
        break
    if (step + 1) % cfg.OUTPUT_EVERY == 0 or step == cfg.NSTEPS - 1:
        u_io.interpolate(ns.u_)
        fu.write_function(u_io, t)
        fp.write_function(ns.p_, t)
        disp_w.x.array[:] = wall.x.x.array - wall.x_ref
        disp_v.x.array[:] = valve.x.x.array - valve.x_ref
        dw_io.interpolate(disp_w)
        dv_io.interpolate(disp_v)
        fw.write_function(dw_io, t)
        fv.write_function(dv_io, t)
        save_snapshot(step + 1, t)
    if step == start or (step + 1) % cfg.CHECKPOINT_EVERY == 0 or step == cfg.NSTEPS - 1:
        save_checkpoint(step + 1)

for fx in (fu, fp, fw, fv):
    fx.close()
if rank == 0:
    hist.close()
    print(f"done in {time.time() - t0:.0f}s -> {OUT}", flush=True)

if failed:
    raise RuntimeError("Stopped because of an invalid coupled state")
