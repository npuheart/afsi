# https://swanlab.cn/@SimCardiac/ideal_valve_2D/charts
# https://swanlab.cn/@SimCardiac/demo-340/charts

import os
from mpi4py import MPI
from petsc4py import PETSc

import numpy as np

import dolfinx
from dolfinx import log
from dolfinx.fem import (Function, functionspace,
                         dirichletbc, locate_dofs_topological)
from dolfinx.mesh import CellType, GhostMode, locate_entities, meshtags
from basix.ufl import element

from ufl import (FacetNormal, Identity, Measure, TestFunction, TrialFunction, inv, ln, det,
                 as_vector, div, dot, ds, dx, inner, lhs, grad, nabla_grad, rhs, sym, system)
from dolfinx.fem import form, assemble_scalar

from afsic import ChorinSolver, IPCSSolver, TimeManager
from afsic import swanlab_init, swanlab_upload
from dolfinx.fem.petsc import create_vector, assemble_vector
from dolfinx.geometry import bb_tree, compute_colliding_cells, compute_collisions_points

from materials import FRHMaterial

# Define the configuration for the simulation
config = {"nssolver": "chorinsolver",
          "project_name": "demo-340", 
          "tag": "parallel",
          "velocity_order": 2,
          "force_order": 2,
          "pressure_order": 1,
          "num_processors": MPI.COMM_WORLD.size,
          "T": 3.0,
          "dt": 1/16000,
          "rho": 1.0,
          "Lx": 8.0,
          "Ly": 1.61,
          "Nx": 32*4,
          "Ny": 32,
          "Nl": 20,
          "mu": 0.1,
          "E_s": 5.6e5,  # Solid elasticity
          "nu_s": 0.4,
          "beta": 1e8,
          "C0": 2e5,
          "C1": 1e6,
          "kappa": 4e5,  # Guccione model parameter
          "deviatoric": False,
          "fps": 100,  # Frames per second for output
          }

config["num_steps"] = int(config['T']/config['dt'])
# 环境变量 STEPS 覆盖步数（短程验证）：STEPS=20 python main.py
if os.environ.get("STEPS"):
    config["num_steps"] = int(os.environ["STEPS"])
    config["T"] = config["num_steps"] * config["dt"]
_demo_dir = os.path.dirname(os.path.abspath(__file__))
# 数据输出到本地 plot/ 文件夹（与历史数据、plot 代码放一起）
config["output_path"] = os.environ.get("OUTPUT_PATH", os.path.join(_demo_dir, "plot")) + os.sep
os.makedirs(config["output_path"], exist_ok=True)
config["experiment_name"] = "demo-340"
swanlab_init(config['project_name'], config['experiment_name'], config)


###########################################################################################################
##########################################  Fluid #########################################################
###########################################################################################################
# Create mesh
mesh = dolfinx.mesh.create_rectangle(
    comm=MPI.COMM_WORLD,
    points=((0.0, 0.0), (config["Lx"], config["Ly"])),
    n=(config["Nx"], config["Ny"]),
    cell_type=CellType.quadrilateral,
    ghost_mode=GhostMode.shared_facet,
)

# Mark the boundaries
mesh.topology.create_connectivity(1, 2) 
marker_left, marker_right, marker_down, marker_up = 1, 2, 3, 4
boundaries = [(1, lambda x: np.isclose(x[0], 0)),
              (2, lambda x: np.isclose(x[0], config["Lx"])),
              (3, lambda x: np.isclose(x[1], 0)),
              (4, lambda x: np.isclose(x[1], config["Ly"]))]

def fixed_points(x):
    return np.logical_and(np.isclose(x[0],0.0), np.isclose(x[1],0.0))

point_loc = dolfinx.mesh.locate_entities_boundary(mesh, 0, fixed_points)

facet_indices, facet_markers = [], []
fdim = mesh.topology.dim - 1
for (marker, locator) in boundaries:
    facets = locate_entities(mesh, fdim, locator)
    facet_indices.append(facets)
    facet_markers.append(np.full_like(facets, marker))
facet_indices = np.hstack(facet_indices).astype(np.int32)
facet_markers = np.hstack(facet_markers).astype(np.int32)
sorted_facets = np.argsort(facet_indices)
facet_tag = meshtags(
    mesh, fdim, facet_indices[sorted_facets], facet_markers[sorted_facets])

v_cg2 = element("Lagrange", mesh.topology.cell_name(),
                2, shape=(mesh.geometry.dim, ))
v_cg1 = element("Lagrange", mesh.topology.cell_name(),
                1, shape=(mesh.geometry.dim, ))
s_cg1 = element("Lagrange", mesh.topology.cell_name(), 1)
V_io = functionspace(mesh, v_cg1)
V = functionspace(mesh, v_cg2)
Q = functionspace(mesh, s_cg1)

# Define boundary conditions
fdim = mesh.topology.dim - 1
gdim = mesh.geometry.dim
tdim = mesh.topology.dim
class InletVelocity():
    def __init__(self, t):
        self.t = t
    def __call__(self, x):
        values = np.zeros((gdim, x.shape[1]), dtype=PETSc.ScalarType)
        values[0] = 5 * (np.sin(2 * np.pi * self.t) + 1.1) * x[1] * (1.61 - x[1])
        values[1] = 0.0
        return values

# Inlet
u_inlet = Function(V)
inlet_velocity = InletVelocity(0.0)
u_inlet.interpolate(inlet_velocity)
bcu_inlet = dirichletbc(u_inlet, locate_dofs_topological(V, fdim, facet_tag.find(marker_left)))
# Walls
u_nonslip = np.array((0,) * mesh.geometry.dim, dtype=PETSc.ScalarType)
bcu_up = dirichletbc(u_nonslip, locate_dofs_topological(
    V, fdim, facet_tag.find(marker_up)), V)
bcu_down = dirichletbc(u_nonslip, locate_dofs_topological(
    V, fdim, facet_tag.find(marker_down)), V)

# Outlet
bcp_outlet = dirichletbc(0.0, locate_dofs_topological(
    Q, fdim, facet_tag.find(marker_right)), Q)

# Collect boundary conditions
bcu = [bcu_inlet, bcu_up, bcu_down]
bcp = [bcp_outlet]


# Define Solver
# SOLVER=chorin（默认）| ipcs
# IB_DIRECT_LOAD=1：对偶铺展（载荷 b = |dx| f_spread 直接进动量右端）；0：旧 dof-to-dof 路径
# GRAD_DIV=gamma：预测步 grad-div 稳定化系数（0 = 不加）
SOLVER = os.environ.get("SOLVER", "chorin").lower()
IB_DIRECT_LOAD = os.environ.get("IB_DIRECT_LOAD", "0").lower() not in ("0", "", "false", "no")
GRAD_DIV = float(os.environ.get("GRAD_DIV", "0"))
_Solver = IPCSSolver if SOLVER.startswith("ipcs") else ChorinSolver
ns_solver = _Solver(V, Q, bcu, bcp, config['dt'], config['rho'], config['mu'],
                    ib_body_force=not IB_DIRECT_LOAD, grad_div=GRAD_DIV)
if IB_DIRECT_LOAD:
    _Vh = ((config["Lx"] / (config["velocity_order"] * config["Nx"]))
           * (config["Ly"] / (config["velocity_order"] * config["Ny"])))
    _b_direct = create_vector(V)
    ns_solver.ib_load = _b_direct
if MPI.COMM_WORLD.rank == 0:
    print(f"solver={SOLVER}, IB_DIRECT_LOAD={int(IB_DIRECT_LOAD)}, GRAD_DIV={GRAD_DIV:g}")

###########################################################################################################
##########################################  Structure  ####################################################
###########################################################################################################
import ufl

# 固体网格由 generate_mesh.py 生成到 plot/mesh-340.xdmf
mesh_path = os.path.join(_demo_dir, "plot", "mesh-340.xdmf")
with dolfinx.io.XDMFFile(MPI.COMM_WORLD, mesh_path, "r", encoding=dolfinx.io.XDMFFile.Encoding.HDF5) as file:
    structure = file.read_mesh(name="mesh")
    structure.topology.create_connectivity(structure.topology.dim-1, structure.topology.dim)
    ft = file.read_meshtags(structure, "Facet markers")
    ct = file.read_meshtags(structure, "Cell markers")
    valve_up_facets = ft.find(15)
    valve_down_facets = ft.find(4)
    marked_facets = np.hstack([valve_up_facets, valve_down_facets])
    marked_values = np.hstack([np.full_like(valve_up_facets, 15), np.full_like(valve_down_facets, 4)])
    sorted_facets = np.argsort(marked_facets)
    # Create facet tags
    facet_tag = dolfinx.mesh.meshtags(structure, ft.dim, marked_facets[sorted_facets], marked_values[sorted_facets])
    facet_tag.name = ft.name
    cell_tag = ct

metadata = {"quadrature_degree": 4}
dss = ufl.Measure('ds', domain=structure, subdomain_data=facet_tag, metadata=metadata)
dxx = ufl.Measure("dx", domain=structure, subdomain_data=cell_tag, metadata=metadata)

v_cg2 = element("Lagrange", structure.topology.cell_name(),
                config["force_order"], shape=(structure.geometry.dim, ))
v_cg1 = element("Lagrange", structure.topology.cell_name(),
                1, shape=(structure.geometry.dim, ))
Vs = functionspace(structure, v_cg2)
Vs_io = functionspace(structure, v_cg1)

solid_coords = Function(Vs, name="solid_coords")
solid_coords_io = Function(Vs_io, name="solid_coords_io")
solid_force = Function(Vs, name="solid_force")
solid_force_io = Function(Vs_io, name="solid_force_io")
solid_velocity = Function(Vs, name="solid_velocity")

# 定义弱形式
dVs = TestFunction(Vs)
FF = grad(solid_coords)
X0 = ufl.SpatialCoordinate(structure)
x_constraint = solid_coords[0] - X0[0]
y_constraint = solid_coords[1] - X0[1]
circum_constraint = ufl.as_vector((x_constraint, y_constraint))

# f1_d = ufl.as_vector((1, 0))  # 45度
# f1_u = ufl.as_vector((1, 0)) # 45
# f1_d = ufl.as_vector((0, 1))  # 45度
# f1_u = ufl.as_vector((0, 1)) # 45
f1_d = ufl.as_vector((0.70710678118654750, 0.7071067811865475))  # 45度
f1_u = ufl.as_vector((0.70710678118654750, -0.7071067811865475)) # 45
f2_d = ufl.as_vector((0.50000000000000000, 0.8660254037844386)) # 60
f2_u = ufl.as_vector((0.50000000000000000, -0.8660254037844386)) # 60
f3_d = ufl.as_vector((0.25881904510252074, 0.9659258262890682)) # 75
f3_u = ufl.as_vector((0.25881904510252074, -0.9659258262890682)) # 75

# FIBER_ANGLE=45（默认）| 60 | 75 选择纤维方向（与 plot/plot_2.py 的三组一致）
_fiber = {"45": (f1_u, f1_d), "60": (f2_u, f2_d), "75": (f3_u, f3_d)}[os.environ.get("FIBER_ANGLE", "45")]
material_up = FRHMaterial(C0 = config["C0"], C1 = config["C1"], kappa_s = config["kappa"], f1 = _fiber[0])
material_down = FRHMaterial(C0 = config["C0"], C1 = config["C1"], kappa_s = config["kappa"], f1 = _fiber[1])
# material_up = FRHMaterial(C0 = config["C0"], C1 = config["C1"], kappa_s = config["kappa"], f1 = f2_u)
# material_down = FRHMaterial(C0 = config["C0"], C1 = config["C1"], kappa_s = config["kappa"], f1 = f2_d)
# material_up = FRHMaterial(C0 = config["C0"], C1 = config["C1"], kappa_s = config["kappa"], f1 = f3_u)
# material_down = FRHMaterial(C0 = config["C0"], C1 = config["C1"], kappa_s = config["kappa"], f1 = f3_d)

PK1_up = material_up.first_piola_kirchhoff_stress_v1(structure, solid_coords)
PK1_down = material_down.first_piola_kirchhoff_stress_v1(structure, solid_coords)


# L_hat = form(-inner(mu_s*(FF-inv(FF).T) + lambda_s*ln(det(FF))*inv(FF).T, grad(dVs))*dx)
L_hat = -inner(PK1_up, grad(dVs))*dxx(11) # Upper valve
L_hat -= inner(PK1_down, grad(dVs))*dxx(1) # Bottom valve
L_hat -= config["beta"]*ufl.inner(circum_constraint, dVs)*dss(4)
L_hat -= config["beta"]*ufl.inner(circum_constraint, dVs)*dss(15)
L_hat = form(L_hat)
# 能量（论文对偶 vs dof-to-dof 消融）：弹性能 W_h 与边界罚能
_FFe = ufl.grad(solid_coords)
form_W = form(material_up.strain_energy(structure, _FFe) * dxx(11)
              + material_down.strain_energy(structure, _FFe) * dxx(1)
              + 0.5 * config["beta"] * ufl.inner(circum_constraint, circum_constraint) * (dss(4) + dss(15)))
b1 = create_vector(Vs)  # dolfinx 0.10.0: create_vector 需函数空间而非 Form

###########################################################################################################
##########################################  Interaction  ##################################################
###########################################################################################################
from afsic import IBMesh, IBInterpolation
ibmesh = IBMesh(0.0, config["Lx"],0.0, config["Ly"], config["Nx"], config["Ny"], config["velocity_order"])
ib_interpolation = IBInterpolation(ibmesh)
coords_bg = Function(V)
coords_bg.interpolate(lambda x: np.array([x[0], x[1]])) 
solid_coords.interpolate(lambda x: np.array([x[0], x[1]]))
ibmesh.build_map(coords_bg._cpp_object)
ib_interpolation.evaluate_current_points(solid_coords._cpp_object)




###########################################################################################################
##########################################  Output  #######################################################
###########################################################################################################



u_io = Function(V_io)
file_velocity = dolfinx.io.XDMFFile(mesh.comm, config["output_path"]+"velocity.xdmf", "w")
file_solid = dolfinx.io.XDMFFile(mesh.comm, config["output_path"]+"solid_force.xdmf", "w")
file_velocity.write_mesh(mesh)
file_solid.write_mesh(structure)

time_manager = TimeManager(config['T'], config['num_steps'], fps=config['fps'])

form_u_L2 = form(dot(ns_solver.u_, ns_solver.u_) * dx)
form_p_L2 = form(dot(ns_solver.p_, ns_solver.p_) * dx)
form_X_L2 = form(dot(solid_coords, solid_coords) * dx)
form_F_L2 = form(dot(solid_force, solid_force) * dx)
form_volume = form(det(grad(solid_coords)) * dx)

class DomainCollisionChecker:
    def __init__(self, domain):
        self.tree = bb_tree(domain, domain.geometry.dim)
        self.domain = domain

    def eval_point(self, disp, x, y):
        x0 = np.array([x, y, 0.0], dtype=dolfinx.default_scalar_type)
        cell_candidates = compute_collisions_points(self.tree, x0)
        cell = compute_colliding_cells(self.domain, cell_candidates, x0).array
        if len(cell) == 0:
            return [0.0,0.0]
        else:
            first_cell = cell[0]
            return disp.eval(x0, first_cell)[:2]

dcc = DomainCollisionChecker(structure)
# Structural diagnostics of the paper valve table: area A(t) = int det(grad X) dX, and the Jacobian
# sampled at reference vertices, edge midpoints and cell centres (triangles).
_Jexpr = dolfinx.fem.Expression(det(grad(solid_coords)),
                                np.array([[0, 0], [1, 0], [0, 1], [.5, 0], [.5, .5], [0, .5], [1/3, 1/3]],
                                         dtype=np.float64))
_cells_s = np.arange(structure.topology.index_map(structure.topology.dim).size_local, dtype=np.int32)
_form_area = form(det(grad(solid_coords)) * ufl.dx(domain=structure))
_area0 = structure.comm.allreduce(assemble_scalar(_form_area), op=MPI.SUM)
log.set_log_level(log.LogLevel.INFO)
for step in range(config['num_steps']):
    current_time = step * config['dt']
    inlet_velocity.t = current_time
    u_inlet.interpolate(inlet_velocity)
    ns_solver.solve_one_step()
    ib_interpolation.fluid_to_solid(ns_solver.u_._cpp_object, solid_velocity._cpp_object)
    solid_coords.x.array[:] += solid_velocity.x.array[:]*config['dt']
    solid_coords.x.scatter_forward()
    u_L2 = mesh.comm.allreduce(assemble_scalar(form_u_L2), op=MPI.SUM)
    p_L2 = mesh.comm.allreduce(assemble_scalar(form_p_L2), op=MPI.SUM)
    F_L2 = mesh.comm.allreduce(assemble_scalar(form_F_L2), op=MPI.SUM)
    X_L2 = mesh.comm.allreduce(assemble_scalar(form_X_L2), op=MPI.SUM)
    volume = mesh.comm.allreduce(assemble_scalar(form_volume), op=MPI.SUM)
    u_max = ns_solver.u_.x.array.max()
    ib_interpolation.evaluate_current_points(solid_coords._cpp_object)
    with b1.localForm() as loc_2:
        loc_2.set(0)
    assemble_vector(b1, L_hat)
    b1.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
    with b1.getBuffer() as arr:
        solid_force.x.array[:len(arr)] = arr[:]
    ib_interpolation.solid_to_fluid(ns_solver.f._cpp_object, solid_force._cpp_object)
    ns_solver.f.x.scatter_forward()
    if IB_DIRECT_LOAD:
        # 对偶铺展：b_ib = |dx| * f_spread = J^T L
        ns_solver.f.x.petsc_vec.copy(result=_b_direct)
        _b_direct.scale(_Vh)

    us = []
    for point in [[2.0-0.0106,0.91+1e-4]]:
        u = dcc.eval_point(solid_coords, point[0], point[1])
        us.append([u[0], u[1]])

    us = np.array(us)
    global_sum = np.zeros_like(us)
    comm = MPI.COMM_WORLD
    comm.Reduce(us, global_sum, op=MPI.MAX, root=0)

    # 每步能量与叶尖位移（HISTORY 指定 csv 路径）：t, KE, W, KE+W, x_tip, y_tip, u_max (rank-local, signed),
    # max|u_{i,c}| (global), J_min, J_max (sampled), area change (%)
    if os.environ.get("HISTORY"):
        _W = mesh.comm.allreduce(assemble_scalar(form_W), op=MPI.SUM)
        _uabs = mesh.comm.allreduce(float(np.max(np.abs(ns_solver.u_.x.array))), op=MPI.MAX)
        _Jv = _Jexpr.eval(structure, _cells_s)
        _Jmin = structure.comm.allreduce(float(np.min(_Jv)) if _Jv.size else np.inf, op=MPI.MIN)
        _Jmax = structure.comm.allreduce(float(np.max(_Jv)) if _Jv.size else -np.inf, op=MPI.MAX)
        _area = structure.comm.allreduce(assemble_scalar(_form_area), op=MPI.SUM)
        if comm.rank == 0:
            _KE = 0.5 * config["rho"] * u_L2
            with open(os.environ["HISTORY"], "a") as _fh:
                _fh.write(f"{current_time + config['dt']:.8f},{_KE:.10e},{_W:.10e},{_KE + _W:.10e},"
                          f"{global_sum[0][0] - (2.0-0.0106):.10e},{global_sum[0][1] - (0.91+1e-4):.10e},"
                          f"{u_max:.6e},{_uabs:.6e},{_Jmin:.6e},{_Jmax:.6e},{100 * (_area / _area0 - 1):.6e}\n")
    # 每步探针轨迹（供后处理对比文献/历史数据；PROBE_TRACE 指定 csv 路径）
    if comm.rank == 0 and os.environ.get("PROBE_TRACE"):
        with open(os.environ["PROBE_TRACE"], "a") as _fh:
            _fh.write(f"{current_time:.8f},{global_sum[0][0] - (2.0-0.0106):.10e},"
                      f"{global_sum[0][1] - (0.91+1e-4):.10e}\n")

    data_log = {}
    if step == 1 or time_manager.should_output(step):
        u_io.interpolate(ns_solver.u_)
        file_velocity.write_function(u_io, current_time)
        solid_force_io.interpolate(solid_force)
        solid_coords_io.interpolate(solid_coords)
        file_solid.write_function(solid_force_io, current_time)
        file_solid.write_function(solid_coords_io, current_time)
        if MPI.COMM_WORLD.rank == 0:
            data_log["u_norm"] = u_L2
            data_log["u_max"] = u_max
            data_log["p_norm"] = p_L2
            data_log["solid_force_norm"] = F_L2
            data_log["solid_coord_norm"] = X_L2
            data_log["x_displacement"] = global_sum[0][0] - (2.0-0.0106)
            data_log["y_displacement"] = global_sum[0][1] - (0.91+1e-4)
            data_log["volume"] = volume
            print(f"Step {step+1}/{config['num_steps']}, Time: {current_time:.2f}s")
            swanlab_upload(current_time, data_log)



                # "inflow":flow_velocity(0.0,0.805)[0],
                # "data/x_displacement": X0(2.0-0.0106,0.91+1e-4)[0] - (2.0-0.0106),
                # "data/y_displacement": X0(2.0-0.0106,0.91+1e-4)[1] - 0.91,
                # "data/time": t, 
                # "u_max": un.vector().max(), 
                # "u_norm_l2":  un.vector().norm("l2")

# us = []
# dcc = DomainCollisionChecker(structure)
# for point in np.loadtxt('data/ideal_middle_wall.txt'):
#     u = dcc.eval_point(solid_coords, point[0]/10.0+3.5, point[1]/10.0+2.5, 0.0/10.0+2.5)
#     us.append([u[0], u[1]])

# us = np.array(us)
# global_sum = np.zeros_like(us)
# comm = MPI.COMM_WORLD
# comm.Reduce(us, global_sum, op=MPI.MAX, root=0)
# global_sum[0][0]

# if comm.rank == 0:
#     np.savetxt("data/systole-afsi.txt", np.column_stack((global_sum[:, 0], global_sum[:, 1])))



 