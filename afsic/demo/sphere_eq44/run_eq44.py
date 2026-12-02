from afsic import unique_filename
from mpi4py import MPI
from petsc4py import PETSc

import time
import os,json,csv
import ufl
from pathlib import Path
from basix import make_quadrature, CellType as BasixCellType
import requests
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

from afsic import TimeManager
from ChorinSolver_75d49d9 import ChorinSolver
from afsic import swanlab_init, swanlab_upload
from dolfinx.fem.petsc import create_vector, assemble_vector

# Define the configuration for the simulation
config = {"nssolver": "chorinsolver",
          "project_name": "demo-341", 
          "tag": "parallel",
          "velocity_order": 2,
          "force_order": 2,
          "pressure_order": 1,
          "num_processors": MPI.COMM_WORLD.size,
          "T": 10.0,
          "dt": 0.001,
          "rho": 1.0,
          "Lx": 1.0,
          "Ly": 1.0,
          "Lz": 1.0,
          "Nx": 32,
          "Ny": 32,
          "Nz": 32,
          "Nl": 20,
          "mu": 0.01,
          "kappa_stab": 100.0,
          "mu_s": 0.1,  # Solid elasticity
          }

config['dt']=float(os.environ.get('DT',config['dt']))
config['num_steps']=int(os.environ.get('STEPS',round(config['T']/config['dt'])))
config['T']=config['num_steps']*config['dt']
config['output_path']=os.environ['OUTPUT_PATH'].rstrip('/')+'/'
if MPI.COMM_WORLD.rank==0:
    Path(config['output_path']).mkdir(parents=True,exist_ok=False)
    Path(config['output_path'],'config.json').write_text(json.dumps(config,indent=2))
MPI.COMM_WORLD.barrier()



###########################################################################################################
##########################################  Fluid #########################################################
###########################################################################################################
# Create mesh
mesh = dolfinx.mesh.create_box(
    comm=MPI.COMM_WORLD,
    points=((0.0, 0.0, 0.0), (config["Lx"], config["Ly"], config["Lz"])),
    n=(config["Nx"], config["Ny"], config["Nz"]),
    cell_type=CellType.hexahedron,
    ghost_mode=GhostMode.shared_facet,
)

# Mark the boundaries
mesh.topology.create_connectivity(1, 2) 
marker_left, marker_right, marker_down, marker_up, marker_front, marker_back = 1, 2, 3, 4, 5, 6
boundaries = [(1, lambda x: np.isclose(x[0], 0)),
              (2, lambda x: np.isclose(x[0], config["Lx"])),
              (3, lambda x: np.isclose(x[1], 0)),
              (4, lambda x: np.isclose(x[1], config["Ly"])),
              (5, lambda x: np.isclose(x[2], 0)),
              (6, lambda x: np.isclose(x[2], config["Lz"])),
              ]

def fixed_points(x):
    return np.logical_and.reduce((np.isclose(x[0], 0.0), np.isclose(x[1], 0.0), np.isclose(x[2], 0.0)))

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
class UpVelocity():
    def __init__(self, t):
        self.t = t
    def __call__(self, x):
        values = np.zeros((gdim, x.shape[1]), dtype=PETSc.ScalarType)
        values[0] = 1.0
        values[1] = 0.0
        values[2] = 0.0
        return values


# Inlet
u_up = Function(V)
up_velocity = UpVelocity(0.0)
u_up.interpolate(up_velocity)
bcu_up = dirichletbc(u_up, locate_dofs_topological(
    V, fdim, facet_tag.find(marker_up)))
# Walls
u_nonslip = np.array((0,) * mesh.geometry.dim, dtype=PETSc.ScalarType)
bcu_left = dirichletbc(u_nonslip, locate_dofs_topological(
    V, fdim, facet_tag.find(marker_left)), V)
bcu_right = dirichletbc(u_nonslip, locate_dofs_topological(
    V, fdim, facet_tag.find(marker_right)), V)
bcu_down = dirichletbc(u_nonslip, locate_dofs_topological(
    V, fdim, facet_tag.find(marker_down)), V)
bcu_front = dirichletbc(u_nonslip, locate_dofs_topological(
    V, fdim, facet_tag.find(marker_front)), V)
bcu_back = dirichletbc(u_nonslip, locate_dofs_topological(
    V, fdim, facet_tag.find(marker_back)), V)
points_dofs = locate_dofs_topological(
    Q, 0, point_loc)
bcp_point = dirichletbc(0.0, points_dofs,Q)
bcu = [bcu_up, bcu_left, bcu_right, bcu_down, bcu_front, bcu_back]
bcp = [bcp_point]


# Define Solver
ns_solver = ChorinSolver(V, Q, bcu, bcp, config['dt'], config['rho'], config['mu'])

###########################################################################################################
##########################################  Structure  ####################################################
###########################################################################################################
with dolfinx.io.XDMFFile(MPI.COMM_WORLD, str(Path(__file__).resolve().parent / "mesh" / "mesh-341.xdmf"), "r", encoding=dolfinx.io.XDMFFile.Encoding.HDF5) as file:
    structure = file.read_mesh()
# structure = dolfinx.mesh.create_box(
#     comm=MPI.COMM_WORLD,
#     points=((0.4, 0.4, 0.3), (0.8,0.8,0.7)),
#     n=(config["Nx"], config["Ny"], config["Nz"]),
#     cell_type=CellType.hexahedron,
#     ghost_mode=GhostMode.shared_facet,
# )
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
mu_s = config["mu_s"]
lambda_s = 10

FF=ufl.variable(grad(solid_coords))
J_s=det(FF)
energy=.5*mu_s*(J_s**(-2./3.)*inner(FF,FF)-3)+.5*config['kappa_stab']*ln(J_s)**2
stress=ufl.diff(energy,FF)
L_hat=form(-inner(stress,grad(dVs))*dx(metadata={'quadrature_degree':11}))
b1 = create_vector(Vs)

###########################################################################################################
##########################################  Interaction  ##################################################
###########################################################################################################
from afsic import IBMesh3D, IBInterpolation3D
ibmesh = IBMesh3D(0.0, config["Lx"],0.0, config["Ly"],0.0, config["Lz"], config["Nx"], config["Ny"], config["Nz"],config["velocity_order"])
ib_interpolation = IBInterpolation3D(ibmesh)
coords_bg = Function(V)
coords_bg.interpolate(lambda x: np.array([x[0], x[1], x[2]]))
solid_coords.interpolate(lambda x: np.array([x[0], x[1], x[2]]))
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

time_manager = TimeManager(config['T'], config['num_steps'], fps=20)

form_u_L2 = form(dot(ns_solver.u_, ns_solver.u_ ) * dx)
form_p_L2 = form(dot(ns_solver.p_, ns_solver.p_ ) * dx)
form_F_L2 = form(dot(solid_coords, solid_coords ) * dx)
form_volume = form(det(grad(solid_coords))* dx)

log.set_log_level(log.LogLevel.WARNING)
j_expr=dolfinx.fem.Expression(det(grad(solid_coords)),make_quadrature(BasixCellType.tetrahedron,11)[0])
cells=np.arange(structure.topology.index_map(3).size_local,dtype=np.int32)
first_nonpositive=None
started=time.monotonic()
if MPI.COMM_WORLD.rank==0:
    history=open(Path(config['output_path'])/'monitor.csv','w',buffering=1)
    writer=csv.writer(history)
    writer.writerow(['step','time_s','elapsed_seconds','J_min','J_max','volume','ksp1','ksp2','ksp3'])

from checkpoint import Checkpoint
checkpoint = Checkpoint(Path(config['output_path'])/'checkpoints', config, {
    'u_n':ns_solver.u_n, 'u':ns_solver.u_, 'p_n':ns_solver.p_n,
    'p':ns_solver.p_, 'fluid_force':ns_solver.f, 'solid_coords':solid_coords,
    'solid_force':solid_force, 'solid_velocity':solid_velocity})
start_step = 0
if os.environ.get('RESTART_FROM'):
    start_step = checkpoint.load(os.environ['RESTART_FROM'])
    if start_step >= config['num_steps']:
        raise ValueError('Final step must exceed checkpoint step')
    ib_interpolation.evaluate_current_points(solid_coords._cpp_object)
    if MPI.COMM_WORLD.rank == 0:
        print(f'RESTART loaded step {start_step}, t={start_step*config["dt"]}', flush=True)
checkpoint_every = int(os.environ.get('CHECKPOINT_EVERY', '100'))
if checkpoint_every <= 0:
    raise ValueError('CHECKPOINT_EVERY must be positive')

for step in range(start_step, config['num_steps']):
    current_time = step * config['dt']
    up_velocity.t = current_time
    u_up.interpolate(up_velocity)
    ns_solver.solve_one_step()
    converged=all(q.getConvergedReason()>0 for q in [ns_solver.solver1,ns_solver.solver2,ns_solver.solver3])
    if not MPI.COMM_WORLD.allreduce(converged,op=MPI.LAND):
        raise RuntimeError(f'Fluid KSP failed at t={(step+1)*config["dt"]}')
    ib_interpolation.fluid_to_solid(ns_solver.u_._cpp_object, solid_velocity._cpp_object)
    solid_coords.x.array[:] += solid_velocity.x.array[:]*config['dt']
    solid_coords.x.scatter_forward()
    u_L2 = mesh.comm.allreduce(assemble_scalar(form_u_L2), op=MPI.SUM)
    p_L2 = mesh.comm.allreduce(assemble_scalar(form_p_L2), op=MPI.SUM)
    F_L2 = mesh.comm.allreduce(assemble_scalar(form_F_L2), op=MPI.SUM)
    volume = mesh.comm.allreduce(assemble_scalar(form_volume), op=MPI.SUM)

    ib_interpolation.evaluate_current_points(solid_coords._cpp_object)
    with b1.localForm() as loc_2:
        loc_2.set(0)
    guard_values=j_expr.eval(structure,cells)
    min_j=MPI.COMM_WORLD.allreduce(float(guard_values.min()),op=MPI.MIN)
    finite_j=MPI.COMM_WORLD.allreduce(bool(np.isfinite(guard_values).all()),op=MPI.LAND)
    if not finite_j or min_j<=0:
        if MPI.COMM_WORLD.rank==0:
            Path(config['output_path'],'failure.json').write_text(json.dumps({'time_s':(step+1)*config['dt'],'J_min':min_j,'reason':'invalid J before stress assembly'},indent=2))
        raise RuntimeError(f'Invalid J at t={(step+1)*config["dt"]}: {min_j}')
    assemble_vector(b1, L_hat)
    b1.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
    with b1.getBuffer() as arr:
        solid_force.x.array[:len(arr)] = arr[:]
    force_finite=MPI.COMM_WORLD.allreduce(bool(np.isfinite(solid_force.x.array).all()),op=MPI.LAND)
    if not force_finite:
        raise RuntimeError(f'Nonfinite structural force at t={(step+1)*config["dt"]}')
    ib_interpolation.solid_to_fluid(ns_solver.f._cpp_object, solid_force._cpp_object)
    ns_solver.f.x.scatter_forward()

    j_values=j_expr.eval(structure,cells)
    j_min=MPI.COMM_WORLD.allreduce(float(j_values.min()),op=MPI.MIN)
    j_max=MPI.COMM_WORLD.allreduce(float(j_values.max()),op=MPI.MAX)
    actual_time=(step+1)*config['dt']
    if j_min<=0 and first_nonpositive is None:
        first_nonpositive=actual_time
    finite=MPI.COMM_WORLD.allreduce(bool(np.isfinite(j_values).all() and np.isfinite(solid_coords.x.array).all() and np.isfinite(ns_solver.u_.x.array).all() and np.isfinite(solid_force.x.array).all()),op=MPI.LAND)
    if not finite:
        raise RuntimeError(f'Nonfinite field at t={actual_time}')
    if MPI.COMM_WORLD.rank==0:
        writer.writerow([step+1,actual_time,time.monotonic()-started,j_min,j_max,volume,*[q.getConvergedReason() for q in [ns_solver.solver1,ns_solver.solver2,ns_solver.solver3]]])
        if step%20==0 or step+1==config['num_steps']:
            record={'step':step+1,'time_s':actual_time,'J_min':j_min,'J_max':j_max,'first_nonpositive_J_time':first_nonpositive,'elapsed_seconds':time.monotonic()-started}
            Path(config['output_path'],'status.json').write_text(json.dumps(record,indent=2))
            print('ORIGINAL_DEFAULTS',json.dumps(record),flush=True)
    if (step+1)%checkpoint_every == 0 or step+1 == config['num_steps']:
        checkpoint.save(step+1)
    data_log = {}
    if time_manager.should_output(step):
        u_io.interpolate(ns_solver.u_)
        file_velocity.write_function(u_io, actual_time)
        solid_force_io.interpolate(solid_force)
        solid_coords_io.interpolate(solid_coords)
        file_solid.write_function(solid_force_io, actual_time)
        file_solid.write_function(solid_coords_io, actual_time)
        if MPI.COMM_WORLD.rank == 0:
            data_log["u_norm"] = u_L2
            data_log["p_norm"] = p_L2
            data_log["solid_force_norm"] = F_L2
            data_log["volume"] = volume
            print(f"Step {step+1}/{config['num_steps']}, Time: {current_time:.2f}s")
            pass




file_velocity.close()
file_solid.close()
if MPI.COMM_WORLD.rank==0:
    history.close()
    Path(config['output_path'],'completion.json').write_text(json.dumps({'execution_completed':True,'actual_time_s':actual_time,'first_nonpositive_J_time':first_nonpositive,'positive_J_throughout':first_nonpositive is None},indent=2))
