from pathlib import Path
import argparse,json
from mpi4py import MPI
import gmsh
from dolfinx.io import XDMFFile,gmsh as gmshio
from dolfinx import fem
from basix.ufl import element
import ufl,numpy as np
p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--hmax',type=float,required=True);a=p.parse_args()
assert MPI.COMM_WORLD.size==1
out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
gmsh.initialize();gmsh.open(str(Path(__file__).with_name('turek.geo')))
gmsh.option.setNumber('Mesh.MeshSizeMax',a.hmax);gmsh.option.setNumber('Mesh.MeshSizeMin',a.hmax/2)
gmsh.model.mesh.generate(2)
data=gmshio.model_to_mesh(gmsh.model,MPI.COMM_WORLD,0,gdim=2)
m,ct,ft=data.mesh,data.cell_tags,data.facet_tags
gmsh.finalize();m.name='mesh';ct.name='cell_tags';ft.name='facet_tags'
m.topology.create_connectivity(1,2)
assert set(np.unique(ct.values))=={1,2},'Unexpected ball/tail tags'
assert {3,4,5,6}.issubset(set(np.unique(ft.values))),'Missing boundary tags'
with XDMFFile(MPI.COMM_WORLD,str(out/'turek_mesh.xdmf'),'w') as f:
 f.write_mesh(m);f.write_meshtags(ct,m.geometry);f.write_meshtags(ft,m.geometry)
dx=ufl.Measure('dx',domain=m,subdomain_data=ct)
V=fem.functionspace(m,element('Lagrange',m.topology.cell_name(),2,shape=(2,)))
info=dict(hmax_cm=a.hmax,cells=m.topology.index_map(2).size_global,P2_nodes=V.dofmap.index_map.size_global,ball_area_cm2=float(fem.assemble_scalar(fem.form(1*dx(1)))),tail_area_cm2=float(fem.assemble_scalar(fem.form(1*dx(2)))),cell_tags=np.unique(ct.values).tolist(),facet_tags=np.unique(ft.values).tolist(),units='cm')
np.savez_compressed(out/'mesh_preview.npz',points=m.geometry.x[:,:2],cells=m.geometry.dofmap)
(out/'manifest.json').write_text(json.dumps(info,indent=2));print(json.dumps(info),flush=True)
