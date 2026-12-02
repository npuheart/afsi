"""PCA mean AFSI FSI in SI units, with checkpointed full-cycle loading."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import shutil
import time
import traceback
import numpy as np
import basix
import ufl
import dolfinx
from basix.ufl import element
from dolfinx import fem, mesh, io
from dolfinx.fem.petsc import create_vector, assemble_vector
from mpi4py import MPI
from petsc4py import PETSc
from afsic import IBMesh3D, IBInterpolation3D
from IPCSSolver_paper import IPCSSolver
from geometry_bridge import load_geometry
from reference.material import HolzapfelOgdenPDF
from reference.model import CONSTITUTIVE_PARAMS, p_endo_kPa, Ta_kPa

comm = MPI.COMM_WORLD
parser = argparse.ArgumentParser()
parser.add_argument('--out', type=Path, required=True)
parser.add_argument('--arrays', type=Path, default=Path(__file__).resolve().parents[1] / 'mesh/mean_arrays.npz')
parser.add_argument('--n', type=int, default=32)
parser.add_argument('--dt', type=float, default=5e-5)
parser.add_argument('--T', type=float, default=1.)
parser.add_argument('--steps', type=int, default=0)
parser.add_argument('--box', type=float, default=.2)
parser.add_argument('--grad-div', type=float, default=10.)
parser.add_argument('--momentum-pc', choices=['hypre', 'jacobi', 'bjacobi'], default='hypre')
parser.add_argument('--correction-pc', choices=['hypre', 'jacobi', 'bjacobi'], default='jacobi')
parser.add_argument('--solid-degree', type=int, choices=[1, 2], default=2)
parser.add_argument('--unloaded', action='store_true')
parser.add_argument('--resume', action='store_true')
parser.add_argument('--diagnostic-every', type=int, default=20)
parser.add_argument('--checkpoint-every', type=int, default=200)
parser.add_argument('--output-every', type=int, default=200)
parser.add_argument('--fluid-output', action='store_true')
parser.add_argument('--homogeneous-lifting-skip', action='store_true')
parser.add_argument('--cache-static-momentum', action='store_true')
parser.add_argument('--verify-cached-matrix', action='store_true')
args = parser.parse_args()
out = args.out.resolve()
start_clock = time.monotonic()
assert args.dt > 0 and args.T > 0
assert abs(round(args.T / args.dt) * args.dt - args.T) < 1e-12
if comm.rank == 0:
    if out.exists() and any(out.iterdir()) and not args.resume:
        raise RuntimeError('Output exists. Select a fresh path or explicitly resume.')
    out.mkdir(parents=True, exist_ok=True)
comm.barrier()


def write_json(name, data):
    if comm.rank == 0:
        path = out / name
        temporary = Path(str(path) + '.tmp')
        temporary.write_text(json.dumps(data, indent=2) + '\n')
        os.replace(temporary, path)


def integral(form):
    return comm.allreduce(float(fem.assemble_scalar(form)), op=MPI.SUM)


def minimum(values):
    values = np.asarray(values)
    return comm.allreduce(float(values.min()) if values.size else np.inf, op=MPI.MIN)


def maximum(values):
    values = np.asarray(values)
    return comm.allreduce(float(values.max()) if values.size else -np.inf, op=MPI.MAX)


solid, tags, fiber, sheet, base, geometry_checks = load_geometry(args.arrays, comm)
lo = np.array([minimum(solid.geometry.x[:, i]) for i in range(3)])
hi = np.array([maximum(solid.geometry.x[:, i]) for i in range(3)])
translation = np.full(3, args.box / 2) - .5 * (lo + hi)
solid.geometry.x[:] += translation
base += translation
metadata = {'quadrature_degree': 5}
dx_s = ufl.Measure('dx', domain=solid, metadata=metadata)
ds_s = ufl.Measure('ds', domain=solid, subdomain_data=tags, metadata=metadata)
space = fem.functionspace(solid, element('Lagrange', 'tetrahedron', args.solid_degree, shape=(3,)))
position = fem.Function(space, name='material_position')
position.interpolate(lambda x: x[:3])
position.x.scatter_forward()
velocity = fem.Function(space, name='material_velocity')
load = fem.Function(space, name='structural_load')
reference = space.tabulate_dof_coordinates().copy()
reference_values = position.x.array.copy()
owned_s = space.dofmap.index_map.size_local * space.dofmap.index_map_bs
F = ufl.variable(ufl.grad(position))
J = ufl.det(F)
normal = ufl.FacetNormal(solid)
test = ufl.TestFunction(space)
material = HolzapfelOgdenPDF(fiber, sheet, solid, dict(CONSTITUTIVE_PARAMS))
pressure_load = fem.Constant(solid, PETSc.ScalarType(0.))
Edot = ufl.variable(.5 * (F.T * ufl.grad(velocity) + ufl.grad(velocity).T * F))
passive = ufl.diff(material.strain_energy(F), F)
viscous = F * ufl.diff(material.W_visco(Edot), Edot)
active = material.active_pk1(F)
displacement = position - ufl.SpatialCoordinate(solid)
R = ufl.as_vector((0., ufl.SpatialCoordinate(solid)[1] - base[1], ufl.SpatialCoordinate(solid)[2] - base[2]))
radial_displacement = ufl.dot(R, displacement) / ufl.dot(R, R) * R
basal_force = 1e6 * (displacement - radial_displacement)
epicardial_force = 5000. * ufl.dot(velocity, normal) * normal
load_form = fem.form(-ufl.inner(passive + viscous + active, ufl.grad(test)) * dx_s
                     - ufl.inner(pressure_load * ufl.cofac(F) * normal, test) * ds_s(6)
                     - ufl.inner(basal_force, test) * ds_s(5)
                     - ufl.inner(epicardial_force, test) * ds_s(7))
load_vector = create_vector(space)
wall_reference = integral(fem.form(1. * dx_s))
assert abs(wall_reference - 80.96057681777947e-6) < 1e-12
boundary_areas = {str(marker): integral(fem.form(1. * ds_s(marker))) for marker in [5, 6, 7]}
assert all(value > 0 for value in boundary_areas.values())
wall_form = fem.form(J * dx_s)
j_error_form = fem.form((J - 1)**2 * dx_s)
energy_form = fem.form(material.strain_energy(F) * dx_s)
energy_reference = integral(energy_form)
viscous_power_form = fem.form(ufl.inner(viscous, ufl.grad(velocity)) * dx_s)
base_motion_form = fem.form(ufl.inner(displacement, displacement) * ds_s(5))
cell_ids = np.arange(solid.topology.index_map(3).size_local, dtype=np.int32)
quadrature_points = basix.make_quadrature(solid.basix_cell(), 5)[0]
j_expression = fem.Expression(J, quadrature_points)
assert maximum(abs(j_expression.eval(solid, cell_ids) - 1)) < 1e-9
cap = ufl.as_vector(base)
cavity_form = fem.form(-ufl.inner(position - cap, ufl.cofac(F) * normal) / 3. * ds_s(6))
cavity_reference = integral(cavity_form)
assert cavity_reference > 0

fluid = mesh.create_box(comm, [[0., 0., 0.], [args.box]*3], [args.n]*3,
                        cell_type=mesh.CellType.hexahedron, ghost_mode=mesh.GhostMode.shared_facet)
V = fem.functionspace(fluid, element('Lagrange', 'hexahedron', 2, shape=(3,)))
Q = fem.functionspace(fluid, element('Lagrange', 'hexahedron', 1))
facets = mesh.locate_entities_boundary(fluid, 2, lambda x:
    np.isclose(x[0], 0) | np.isclose(x[0], args.box) |
    np.isclose(x[1], 0) | np.isclose(x[1], args.box) |
    np.isclose(x[2], 0) | np.isclose(x[2], args.box))
bcu = [fem.dirichletbc(np.zeros(3, dtype=PETSc.ScalarType), fem.locate_dofs_topological(V, 2, facets), V)]
pressure_pin = fem.locate_dofs_geometrical(Q, lambda x: np.isclose(x[0], 0) & np.isclose(x[1], 0) & np.isclose(x[2], 0))
bcp = [fem.dirichletbc(PETSc.ScalarType(0.), pressure_pin, Q)]
solver = IPCSSolver(V, Q, bcu, bcp, args.dt, 1000., .004, ib_body_force=False, grad_div=args.grad_div,
                    cache_static_momentum=args.cache_static_momentum,
                    verify_cached_matrix=args.verify_cached_matrix)
# Every Dirichlet datum defined above is exactly zero. Its lifting contribution vanishes.
solver.homogeneous_bcs = args.homogeneous_lifting_skip
for index, ksp in enumerate([solver.solver1, solver.solver2, solver.solver3]):
    ksp.setType('bcgs' if index == 0 else 'cg')
    pc_type = args.momentum_pc if index == 0 else ('hypre' if index == 1 else args.correction_pc)
    ksp.getPC().setType(pc_type)
    if pc_type == 'hypre':
        ksp.getPC().setHYPREType('boomeramg')
    ksp.setTolerances(rtol=1e-8, atol=1e-12, max_it=1000)
    ksp.setErrorIfNotConverged(True)
solver.ib_load = create_vector(V)
ibmesh = IBMesh3D(0., args.box, 0., args.box, 0., args.box, args.n, args.n, args.n, 2)
coupling = IBInterpolation3D(ibmesh)
fluid_coordinates = fem.Function(V)
fluid_coordinates.interpolate(lambda x: x[:3])
ibmesh.build_map(fluid_coordinates._cpp_object)
coupling.evaluate_current_points(position._cpp_object)
spacing = args.box / (2*args.n)
lattice_volume = spacing**3
owned_f = V.dofmap.index_map.size_local * V.dofmap.index_map_bs
kinetic_form = fem.form(.5*1000.*ufl.inner(solver.u_, solver.u_)*ufl.dx)
divergence_form = fem.form(ufl.div(solver.u_)**2*ufl.dx)
fields = {'position': position, 'solid_velocity': velocity, 'fluid_velocity': solver.u_,
          'u_n': solver.u_n, 'u_n1': solver.u_n1, 'pressure': solver.p_,
          'tentative': solver.u_s, 'increment': solver.phi}
source_hashes = {str(path.relative_to(Path(__file__).parent)): hashlib.sha256(path.read_bytes()).hexdigest()
                 for path in sorted(Path(__file__).parent.rglob('*.py'))}
parameters = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
              if key not in ['out', 'resume', 'steps', 'diagnostic_every', 'checkpoint_every', 'output_every', 'fluid_output']}
signature = json.dumps({'parameters': parameters, 'source': source_hashes,
                        'mesh_sha256': hashlib.sha256(args.arrays.read_bytes()).hexdigest()}, sort_keys=True)
requested_steps = round(args.T / args.dt)
configuration = {'case': 'PCA mean LV, all 40 scores zero', 'units': 'm, kg, s, Pa',
    'parameters': parameters, 'source_hashes': source_hashes, 'ranks': comm.size,
    'dolfinx': dolfinx.__version__, 'petsc': PETSc.Sys.getVersion(),
    'solid_nodes_P2': space.dofmap.index_map.size_global, 'solid_cells': solid.topology.index_map(3).size_global,
    'fluid_cells': args.n**3, 'fluid_velocity_scalar_nodes': V.dofmap.index_map.size_global,
    'fluid_pressure_nodes': Q.dofmap.index_map.size_global, 'mesh_translation_m': translation.tolist(),
    'geometry_checks': geometry_checks, 'boundary_areas_m2': boundary_areas,
    'wall_volume0_m3': wall_reference, 'cavity_surface_volume0_mL': cavity_reference*1e6,
    'rho_kg_m3': 1000., 'mu_Pa_s': .004, 'material': CONSTITUTIVE_PARAMS,
    'epi_damping_Pa_s_per_m': 5000., 'base_penalty_Pa_per_m': 1e6,
    'structural_time_update': 'explicit; viscous stress uses previous material velocity',
    'load_time': 't_n; updated state at t_n+dt', 'coupling': 'Peskin four-point, direct assembled adjoint load',
    'cavity_definition': '-int_endo ((position-reference_base_center).cofac(F)N)/3',
    'requested_time_s': args.T, 'requested_steps': requested_steps}
step0 = 0
if args.resume:
    info = json.loads((out/'latest_checkpoint.json').read_text())
    assert info['signature'] == signature and info['ranks'] == comm.size
    with np.load(out/info['folder']/f'rank_{comm.rank:04d}.npz') as checkpoint:
        assert np.array_equal(checkpoint['reference'], reference)
        for name, function in fields.items():
            function.x.array[:] = checkpoint[name]
            function.x.scatter_forward()
        solver._first_step = bool(checkpoint['first_step'])
    step0 = info['step']
else:
    write_json('config.json', configuration)
end_step = min(requested_steps, step0 + args.steps) if args.steps else requested_steps


def status(step, state):
    write_json('status.json', {'status': state, 'completed_steps': step, 'physical_time_s': step*args.dt,
                             'requested_time_s': args.T, 'complete': step == requested_steps,
                             'seconds_this_segment': time.monotonic()-start_clock})


def checkpoint(step):
    folder = out/f'checkpoint_{step:07d}'
    if comm.rank == 0:
        folder.mkdir(exist_ok=True)
    comm.barrier()
    data = {name: function.x.array for name, function in fields.items()}
    data.update(reference=reference, first_step=solver._first_step)
    temporary = folder/f'rank_{comm.rank:04d}.tmp'
    with temporary.open('wb') as handle:
        np.savez_compressed(handle, **data)
    os.replace(temporary, folder/f'rank_{comm.rank:04d}.npz')
    comm.barrier()
    write_json('latest_checkpoint.json', {'step': step, 'time_s': step*args.dt,
                'signature': signature, 'ranks': comm.size, 'folder': folder.name})
    if comm.rank == 0:
        for previous in sorted(out.glob('checkpoint_[0-9]*'))[:-2]:
            shutil.rmtree(previous)
    comm.barrier()


fluid_writer = None
if args.fluid_output:
    visual_space = fem.functionspace(fluid, element('Lagrange', 'hexahedron', 1, shape=(3,)))
    visual_velocity = fem.Function(visual_space, name='velocity_Q1_visualization')
    fluid_writer = io.XDMFFile(comm, str(out/f'fluid_from_{step0:07d}.xdmf'), 'w')
    fluid_writer.write_mesh(fluid)


def snapshot(step):
    parts = comm.gather({'reference': reference[:owned_s//3],
                         'position': position.x.array[:owned_s].reshape(-1, 3),
                         'velocity': velocity.x.array[:owned_s].reshape(-1, 3)}, root=0)
    if comm.rank == 0:
        np.savez_compressed(out/f'solid_{step:07d}.npz', time_s=step*args.dt,
                            **{name: np.vstack([part[name] for part in parts])
                               for name in ['reference', 'position', 'velocity']})
    if fluid_writer:
        visual_velocity.interpolate(solver.u_)
        visual_velocity.x.scatter_forward()
        fluid_writer.write_function(visual_velocity, step*args.dt)
        fluid_writer.write_function(solver.p_, step*args.dt)


if step0 == 0:
    checkpoint(0)
    snapshot(0)
status(step0, 'running')
last_step = step0
loop_start = time.monotonic()
try:
    for step in range(step0, end_step):
        step_start = time.monotonic()
        state_step = step + 1
        load_time = step*args.dt
        pressure_load.value = 0. if args.unloaded else 1000.*p_endo_kPa(load_time)
        material.tau.value = 0. if args.unloaded else 1000.*Ta_kPa(load_time)
        points = position.x.array[:owned_s].reshape(-1, 3)
        if minimum(np.minimum(points, args.box-points)) < 2*spacing:
            raise RuntimeError('Structure reaches the truncated-kernel boundary band')
        coupling.evaluate_current_points(position._cpp_object)
        with load_vector.localForm() as local:
            local.set(0.)
        assemble_vector(load_vector, load_form)
        load_vector.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)
        load.x.array[:owned_s] = load_vector.array_r[:owned_s]
        if not comm.allreduce(bool(np.isfinite(load.x.array[:owned_s]).all()), op=MPI.LAND):
            raise RuntimeError('Non-finite structural load')
        assembly_end = time.monotonic()
        coupling.solid_to_fluid(solver.f._cpp_object, load._cpp_object)
        solver.f.x.scatter_forward()
        solver.f.x.petsc_vec.copy(result=solver.ib_load)
        solver.ib_load.scale(lattice_volume)
        spreading_end = time.monotonic()
        solver.solve_one_step()
        fluid_end = time.monotonic()
        coupling.fluid_to_solid(solver.u_._cpp_object, velocity._cpp_object)
        velocity.x.scatter_forward()
        interpolation_end = time.monotonic()
        solid_power = comm.allreduce(float(load.x.array[:owned_s] @ velocity.x.array[:owned_s]), op=MPI.SUM)
        fluid_power = comm.allreduce(float(lattice_volume*(solver.f.x.array[:owned_f] @ solver.u_.x.array[:owned_f])), op=MPI.SUM)
        position.x.array[:owned_s] += args.dt*velocity.x.array[:owned_s]
        position.x.scatter_forward()
        if not comm.allreduce(bool(np.isfinite(position.x.array[:owned_s]).all()), op=MPI.LAND):
            raise RuntimeError('Non-finite structural coordinates')
        last_step = state_step
        if state_step == step0+1 or state_step % args.diagnostic_every == 0 or state_step == end_step:
            jacobians = j_expression.eval(solid, cell_ids)
            wall_volume = integral(wall_form)
            row = {'step': state_step, 'time_s': state_step*args.dt, 'load_time_s': load_time,
                'p_endo_kPa': float(pressure_load.value)/1000., 'Ta_kPa': float(material.tau.value)/1000.,
                'cavity_surface_mL': integral(cavity_form)*1e6, 'wall_volume_m3': wall_volume,
                'wall_drift_pct': 100.*(wall_volume/wall_reference-1),
                'J_min': minimum(jacobians), 'J_max': maximum(jacobians),
                'J_RMS_error': np.sqrt(max(0., integral(j_error_form))/wall_reference),
                'max_displacement_m': maximum(np.linalg.norm((position.x.array[:owned_s]-reference_values[:owned_s]).reshape(-1, 3), axis=1)),
                'max_solid_speed_m_s': maximum(np.linalg.norm(velocity.x.array[:owned_s].reshape(-1, 3), axis=1)),
                'max_fluid_speed_component_m_s': maximum(abs(solver.u_.x.array[:owned_f])),
                'base_motion_RMS_m': np.sqrt(max(0., integral(base_motion_form))/boundary_areas['5']),
                'elastic_energy_J': integral(energy_form)-energy_reference,
                'fluid_kinetic_energy_J': integral(kinetic_form),
                'solid_viscous_power_W': integral(viscous_power_form),
                'fluid_divergence_L2': np.sqrt(max(0., integral(divergence_form))),
                'power_pairing_error': abs(solid_power-fluid_power)/max(1., abs(solid_power), abs(fluid_power)),
                'seconds': time.monotonic()-start_clock, 'loop_seconds': time.monotonic()-loop_start,
                'load_assembly_seconds': assembly_end-step_start,
                'spreading_seconds': spreading_end-assembly_end,
                'fluid_solve_seconds': fluid_end-spreading_end,
                'interpolation_seconds': interpolation_end-fluid_end}
            row.update(solver.last_timings)
            for index in [1, 2, 3]:
                ksp = getattr(solver, f'solver{index}')
                row[f'ksp{index}_reason'] = int(ksp.getConvergedReason())
                row[f'ksp{index}_iterations'] = int(ksp.getIterationNumber())
            if comm.rank == 0:
                history = out/'monitor.csv'
                new_file = not history.exists()
                with history.open('a', newline='') as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(row))
                    if new_file:
                        writer.writeheader()
                    writer.writerow(row)
                print(json.dumps(row), flush=True)
            if not all(np.isfinite(value) for value in row.values()) or row['J_min'] <= 0:
                raise RuntimeError('Non-finite diagnostic or inverted structural element')
            status(state_step, 'running')
        if state_step % args.output_every == 0 or state_step == end_step:
            snapshot(state_step)
        if state_step % args.checkpoint_every == 0 or state_step == end_step:
            checkpoint(state_step)
    status(last_step, 'complete' if last_step == requested_steps else 'segment_complete')
except BaseException as error:
    write_json('failure.json', {'error': str(error), 'last_step': last_step,
               'last_time_s': last_step*args.dt, 'traceback': traceback.format_exc()})
    status(last_step, 'failed')
    traceback.print_exc()
    comm.Abort(1)
finally:
    if fluid_writer:
        fluid_writer.close()
if comm.rank == 0:
    print('FINISHED', last_step, last_step*args.dt, flush=True)
