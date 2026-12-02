"""Atomic, same-MPI-layout checkpoints for the sphere driver."""
import hashlib
import json
import os
import shutil
from pathlib import Path
import numpy as np
from mpi4py import MPI

class Checkpoint:
    def __init__(self, root, config, fields):
        self.comm = MPI.COMM_WORLD
        self.root = Path(root)
        self.fields = fields
        keys = ['dt','rho','mu','mu_s','kappa_stab','Nx','Ny','Nz','velocity_order','pressure_order','force_order']
        self.physics = {k: config[k] for k in keys}
        self.physics['solver_sha256'] = hashlib.sha256(Path('ChorinSolver_75d49d9.py').read_bytes()).hexdigest()
        self.layout = {}
        for name, field in fields.items():
            digest = hashlib.sha256()
            space = field.function_space
            for arr in [space.tabulate_dof_coordinates(), space.dofmap.list, space.mesh.geometry.x]:
                digest.update(np.asarray(arr).tobytes())
            self.layout[name] = digest.hexdigest()

    def save(self, step):
        pending = self.root / f'.step_{step:08d}.pending'
        final = self.root / f'step_{step:08d}'
        if self.comm.rank == 0:
            self.root.mkdir(parents=True, exist_ok=True)
            pending.mkdir(exist_ok=False)
        self.comm.barrier()
        error = None
        try:
            target = pending / f'rank_{self.comm.rank:04d}.npz'
            with target.open('wb') as stream:
                np.savez(stream, **{k:v.x.array.copy() for k,v in self.fields.items()}, layout=json.dumps(self.layout))
                stream.flush()
                os.fsync(stream.fileno())
        except Exception as exc:
            error = repr(exc)
        errors = self.comm.allgather(error)
        if any(errors):
            raise RuntimeError(f'Checkpoint write failed: {errors}')
        if self.comm.rank == 0:
            manifest = {'schema':1,'step':step,'time_s':step*self.physics['dt'],'mpi_size':self.comm.size,'physics':self.physics}
            (pending/'manifest.json').write_text(json.dumps(manifest, indent=2))
            pending.rename(final)
            latest = self.root/'latest.tmp'
            latest.write_text(final.name+'\n')
            latest.replace(self.root/'latest.txt')
            for old in sorted(self.root.glob('step_*'))[:-2]:
                shutil.rmtree(old)
        self.comm.barrier()

    def load(self, path):
        path = Path(path)
        error = None
        values = {}
        step = 0
        try:
            meta = json.loads((path/'manifest.json').read_text())
            if meta['schema'] != 1 or meta['mpi_size'] != self.comm.size or meta['physics'] != self.physics:
                raise ValueError('Checkpoint schema, MPI size or physical configuration differs')
            with np.load(path/f'rank_{self.comm.rank:04d}.npz', allow_pickle=False) as data:
                if json.loads(str(data['layout'])) != self.layout:
                    raise ValueError('Mesh/DOF partition differs from checkpoint')
                for name, field in self.fields.items():
                    value = data[name].copy()
                    if value.shape != field.x.array.shape or not np.isfinite(value).all():
                        raise ValueError(f'Invalid checkpoint field {name}')
                    values[name] = value
            step = int(meta['step'])
        except Exception as exc:
            error = repr(exc)
        errors = self.comm.allgather(error)
        if any(errors):
            raise RuntimeError(f'Checkpoint read rejected: {errors}')
        for name, field in self.fields.items():
            field.x.array[:] = values[name]
            # Full local arrays include ghosts and preserve the exact solver state.
        return step
