"""Lossless PCA mean mesh import without mixing h5py and solver HDF5 libraries."""
from pathlib import Path
import numpy as np
import ufl
from basix.ufl import element
from dolfinx import fem, mesh
from mpi4py import MPI


def load_geometry(path, comm):
    with np.load(Path(path)) as data:
        points = data['points_cm'] * 0.01
        cells = data['tetra'].astype(np.int64)
        facet_topology = data['facet_topology']
        facet_values = data['facet_values'].ravel()
        fibers = data['fibers']
        sheets = data['sheets']
    domain = ufl.Mesh(element('Lagrange', 'tetrahedron', 1, shape=(3,)))
    partitioner = mesh.create_cell_partitioner(mesh.GhostMode.shared_facet)
    local_cells = cells if comm.rank == 0 else np.empty((0, 4), dtype=np.int64)
    local_points = points if comm.rank == 0 else np.empty((0, 3))
    solid = mesh.create_mesh(comm, local_cells, domain, local_points, partitioner=partitioner)
    solid.topology.create_entities(2)
    solid.topology.create_connectivity(2, 0)
    solid.topology.create_connectivity(3, 0)
    cell_vertices = solid.topology.connectivity(3, 0).array.reshape(-1, 4)
    input_ids = solid.geometry.input_global_indices[solid.geometry.dofmap]
    vertex_map = solid.topology.index_map(0)
    vertex_ids = np.full(vertex_map.size_local + vertex_map.num_ghosts, -1, dtype=np.int64)
    for cell in range(len(cell_vertices)):
        vertex_ids[cell_vertices[cell]] = input_ids[cell]
    assert np.all(vertex_ids >= 0)
    boundary_lookup = {tuple(sorted(map(int, face))): int(value)
                       for face, value in zip(facet_topology, facet_values)}
    faces = solid.topology.connectivity(2, 0).array.reshape(-1, 3)
    indices, values = [], []
    for index in range(solid.topology.index_map(2).size_local):
        key = tuple(sorted(map(int, vertex_ids[faces[index]])))
        if key in boundary_lookup:
            indices.append(index)
            values.append(boundary_lookup[key])
    tags = mesh.meshtags(solid, 2, np.asarray(indices, dtype=np.int32), np.asarray(values, dtype=np.int32))
    space = fem.functionspace(solid, element('DG', 'tetrahedron', 0, shape=(3,)))
    fiber = fem.Function(space, name='fiber')
    sheet = fem.Function(space, name='sheet')
    original_cells = solid.topology.original_cell_index
    # Original cell indices map directly to the frozen source's cellwise fields.
    for cell, original in enumerate(original_cells):
        local_center = solid.geometry.x[solid.geometry.dofmap[cell]].mean(axis=0)
        expected_center = points[cells[original]].mean(axis=0)
        assert np.linalg.norm(local_center - expected_center) < 1e-10
        dof = space.dofmap.cell_dofs(cell)[0]
        fiber.x.array[3*dof:3*dof+3] = fibers[original]
        sheet.x.array[3*dof:3*dof+3] = sheets[original]
    fiber.x.scatter_forward()
    sheet.x.scatter_forward()
    base_vertices = np.unique(facet_topology[facet_values == 5].ravel())
    base_center = 0.5 * (points[base_vertices].min(axis=0) + points[base_vertices].max(axis=0))
    checks = {
        'source_vertices': len(points), 'source_tetrahedra': len(cells),
        'fiber_norm_range': [float(np.linalg.norm(fibers, axis=1).min()), float(np.linalg.norm(fibers, axis=1).max())],
        'sheet_norm_range': [float(np.linalg.norm(sheets, axis=1).min()), float(np.linalg.norm(sheets, axis=1).max())],
        'fiber_sheet_dot_max': float(np.abs(np.einsum('ij,ij->i', fibers, sheets)).max()),
    }
    assert np.allclose(np.linalg.norm(fibers, axis=1), 1, atol=1e-8)
    assert np.allclose(np.linalg.norm(sheets, axis=1), 1, atol=1e-8)
    return solid, tags, fiber, sheet, base_center, checks
