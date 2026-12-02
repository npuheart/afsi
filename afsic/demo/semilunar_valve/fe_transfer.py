"""Normalized FE-mass-weighted IB transfer, paired by transposition.

For the native uniform-node IB operators J0 and S0=J0.T/dV, use
    N = diag(J0 M 1 / dV), J = N^-1 J0 M / dV,
    B = M S0 N^-1 F.
The returned spread field is B/dV, matching the driver's direct-load API.
M is the unconstrained Q2 mass matrix; momentum boundary conditions remain
applied by the fluid solver. This is an experimental paired transfer, not a
change to the physical mass, material or wall mask.
"""
import numpy as np
from mpi4py import MPI
from dolfinx.fem import Function, functionspace, form
from dolfinx.fem.petsc import assemble_matrix
from basix.ufl import element
from ufl import TrialFunction, TestFunction, inner, dx


class FEMassAction:
    def __init__(self, V, volume):
        self.V, self.volume = V, volume
        self.S = functionspace(V.mesh, element('Lagrange', V.mesh.topology.cell_name(), 2))
        if not np.allclose(self.S.tabulate_dof_coordinates(), V.tabulate_dof_coordinates()):
            raise RuntimeError('Scalar/vector Q2 ordering differs')
        self.matrix = assemble_matrix(form(inner(TrialFunction(self.S), TestFunction(self.S))*dx))
        self.matrix.assemble()
        self.source, self.target = Function(self.S), Function(self.S)
        self.ones_mass = Function(V)
        ones = Function(V)
        ones.x.array[:] = 1.
        self.apply(ones._cpp_object, self.ones_mass._cpp_object, 1./volume)

    def apply(self, source, target, scale=1.):
        src = source.x.array.reshape(-1, 3)
        dst = target.x.array.reshape(-1, 3)
        for j in range(3):
            self.source.x.array[:] = src[:, j]
            self.source.x.scatter_forward()
            self.matrix.mult(self.source.x.petsc_vec, self.target.x.petsc_vec)
            self.target.x.scatter_forward()
            dst[:, j] = scale*self.target.x.array


class FEWeightedTransfer:
    def __init__(self, native, mass, solid_space):
        self.native, self.mass = native, mass
        self.normal = Function(solid_space)
        self.scaled_force = Function(solid_space)
        self.weighted_velocity = Function(mass.V)
        self.raw_spread = Function(mass.V)
        self.comm = solid_space.mesh.comm
        self.n = solid_space.dofmap.index_map.size_local * solid_space.dofmap.index_map_bs

    def evaluate_current_points(self, position):
        self.native.evaluate_current_points(position)
        self.native.fluid_to_solid(self.mass.ones_mass._cpp_object, self.normal._cpp_object)
        self.normal.x.scatter_forward()
        a = self.normal.x.array[:self.n]
        good = bool(np.isfinite(a).all() and (a > 1.e-8).all())
        if not self.comm.allreduce(good, op=MPI.LAND):
            raise RuntimeError('FE kernel normalization is nonpositive or nonfinite')

    def fluid_to_solid(self, fluid, solid):
        self.mass.apply(fluid, self.weighted_velocity._cpp_object, 1./self.mass.volume)
        self.native.fluid_to_solid(self.weighted_velocity._cpp_object, solid)
        solid.x.array[:self.n] /= self.normal.x.array[:self.n]

    def solid_to_fluid(self, fluid, solid):
        self.scaled_force.x.array[:] = solid.x.array/self.normal.x.array
        self.scaled_force.x.scatter_forward()
        self.native.solid_to_fluid(self.raw_spread._cpp_object, self.scaled_force._cpp_object)
        self.raw_spread.x.scatter_forward()
        self.mass.apply(self.raw_spread._cpp_object, fluid, 1./self.mass.volume)
