from petsc4py import PETSc
from mpi4py import MPI

import os
import numpy as np

import dolfinx
from dolfinx import log
from dolfinx.fem import Function, functionspace, dirichletbc, locate_dofs_topological
from dolfinx.mesh import CellType, GhostMode, locate_entities, meshtags
from basix.ufl import element

from ufl import (
    FacetNormal,
    Identity,
    Measure,
    SpatialCoordinate,
    TestFunction,
    TrialFunction,
    inv,
    ln,
    det,
    as_vector,
    div,
    dot,
    ds,
    dx,
    inner,
    lhs,
    grad,
    nabla_grad,
    rhs,
    sym,
    system,
)
from dolfinx.fem import form, assemble_scalar

from afsic import IPCSSolver, ChorinSolver, TimeManager
from dolfinx.fem.petsc import create_vector, assemble_vector, assemble_matrix
from pathlib import Path
import argparse,json,time,hashlib,csv
parser=argparse.ArgumentParser()
parser.add_argument('--out',required=True)
parser.add_argument('--mesh',required=True)
parser.add_argument('--nx',type=int,required=True)
parser.add_argument('--dt',type=float,required=True)
parser.add_argument('--T',type=float,default=10.)
parser.add_argument('--steps',type=int,default=0)
parser.add_argument('--gamma',type=float,default=100.)
parser.add_argument('--ramp',type=float,default=0.)
parser.add_argument('--kappa-hat',type=float,default=1.)
parser.add_argument('--checkpoint-every',type=int,default=1000)
parser.add_argument('--diagnostic-every',type=int,default=100)
args=parser.parse_args()
comm=MPI.COMM_WORLD
out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
settings=out/'case_settings.json'
if settings.exists():
 overrides=json.loads(settings.read_text());assert set(overrides)<= {'kappa_hat'}
 if 'kappa_hat' in overrides:args.kappa_hat=float(overrides['kappa_hat'])
assert args.nx%6==0 and args.dt>0
config=dict(Lx=246.,Ly=41.,Nx=args.nx,Ny=args.nx//6,velocity_order=2,force_order=2,dt=args.dt,T=args.T,rho=1.,mu=10.,mu_s=1e7,lambda_s=8e7,beta=1e6,Um=200.,num_steps=round(args.T/args.dt))
os.environ.update(SOLVER='ipcs',SOLID_LAW='svk',IB_DIRECT_LOAD='1',IB_CONSISTENT='0',RAMP_T=str(args.ramp),KAPPA_HAT=str(args.kappa_hat),PENALTY_MODE='paper',ETA_HAT='0',BALL_STIFFNESS_FACTOR='1',FREEZE_SOLID='0',FREEZE_FORCE_AT='')
if comm.rank==0:
 (out/'config.json').write_text(json.dumps(dict(vars(args),config=config,units='cm,g,s',variant='modified demo402; equal density; elastic cylinder with tether; not canonical FSI2',source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2))



def pressure_waveform(t, period, amp, fast_ratio, waveform="sin"):
    """Return pressure at time t.

    waveform:
        'sin'       – symmetric sine
        'fast_open' – piecewise linear two-segment:
                      [0, fast_ratio*T]         : 0 -> amp  (fast rise)
                      [fast_ratio*T, T]         : amp -> 0  (slow fall)
    """
    phase = (t % period) / period  # in [0, 1)
    if waveform == "sin":
        return amp * np.sin(2 * np.pi * phase)
    # # fast_open: slow 0→-amp, fast -amp→amp, slow amp→-amp, repeat
    # s1 = (1.0 - fast_ratio) / 2.0   # phase fraction for first slow segment
    # s2 = s1 + fast_ratio              # phase fraction at end of fast segment
    # if phase < s1:
    #     return -amp * (phase / s1)
    # elif phase < s2:
    #     return amp * (-1.0 + 2.0 * (phase - s1) / fast_ratio)
    # else:
    #     return amp * (1.0 - (phase - s2) / s1)
    # fast_open (default asymmetric)
    if phase < fast_ratio:
        return amp * (phase / fast_ratio)
    else:
        return amp * (1.0 - (phase - fast_ratio) / (1.0 - fast_ratio))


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
marker_inlet, marker_outlet, marker_bottom, marker_top = 14, 12, 11, 13
boundaries = [
    (14, lambda x: np.isclose(x[0], 0)),  # inlet (left)
    (12, lambda x: np.isclose(x[0], config["Lx"])),  # outlet (right)
    (11, lambda x: np.isclose(x[1], 0)),  # bottom
    (13, lambda x: np.isclose(x[1], config["Ly"])), # top
]
facet_indices, facet_markers = [], []
fdim = mesh.topology.dim - 1
for marker, locator in boundaries:
    facets = locate_entities(mesh, fdim, locator)
    facet_indices.append(facets)
    facet_markers.append(np.full_like(facets, marker))
facet_indices = np.hstack(facet_indices).astype(np.int32)
facet_markers = np.hstack(facet_markers).astype(np.int32)
sorted_facets = np.argsort(facet_indices)
facet_tag = meshtags(
    mesh, fdim, facet_indices[sorted_facets], facet_markers[sorted_facets]
)

v_cg2 = element("Lagrange", mesh.topology.cell_name(), 2, shape=(mesh.geometry.dim,))
v_cg1 = element("Lagrange", mesh.topology.cell_name(), 1, shape=(mesh.geometry.dim,))
s_cg1 = element("Lagrange", mesh.topology.cell_name(), 1)
V_io = functionspace(mesh, v_cg1)
V = functionspace(mesh, v_cg2)
Q = functionspace(mesh, s_cg1)

# Define boundary conditions
fdim = mesh.topology.dim - 1
gdim = mesh.geometry.dim
tdim = mesh.topology.dim


# Turek FSI parabolic inlet: u_x(y) = 1.5*Um * y*(Ly-y) / (Ly/2)^2
class InletVelocity:
    def __init__(self, Um, Ly):
        self.t = 0.0
        # 论文入口无斜坡（RAMP_T=0）；原 Turek 基准的 2 s 余弦软启动可设 RAMP_T=2
        self.t_ramp = float(os.environ.get("RAMP_T", "0.0"))
        self.Um = Um
        self.Ly = Ly
        self.scale = 0.0

    def update(self, t):
        self.t = t
        # smooth ramp-up over t_ramp seconds
        if self.t < self.t_ramp:
            self.scale = self.Um * (1.0 - np.cos(np.pi * self.t / self.t_ramp)) / 2.0
        else:
            self.scale = self.Um

    def __call__(self, x):
        values = np.zeros((gdim, x.shape[1]), dtype=PETSc.ScalarType)
        H = self.Ly
        values[0] = 1.5 * self.scale * x[1] * (H - x[1]) / (H / 2.0) ** 2
        return values


inlet_velocity = InletVelocity(config["Um"], config["Ly"])
u_inlet_func = Function(V)
u_inlet_func.interpolate(inlet_velocity)
bcu_inlet = dirichletbc(
    u_inlet_func, locate_dofs_topological(V, fdim, facet_tag.find(marker_inlet))
)

# No-slip on top/bottom (both components = 0), tags 11, 13
u_zero = Function(V)
u_zero.x.array[:] = 0.0
bcu_bottom = dirichletbc(
    u_zero, locate_dofs_topological(V, fdim, facet_tag.find(marker_bottom))
)
bcu_top = dirichletbc(
    u_zero, locate_dofs_topological(V, fdim, facet_tag.find(marker_top))
)

# Pressure outlet (right wall, tag 12)
bcp_outlet = dirichletbc(
    PETSc.ScalarType(0.0),
    locate_dofs_topological(Q, fdim, facet_tag.find(marker_outlet)),
    Q,
)

bcu_outlet_y=dirichletbc(PETSc.ScalarType(0.),locate_dofs_topological(V.sub(1),fdim,facet_tag.find(marker_outlet)),V.sub(1))
bcu = [bcu_inlet, bcu_bottom, bcu_top,bcu_outlet_y]
bcp = [bcp_outlet]

# 实验开关：IB 载荷处理方式（三选一，默认原始实现；不得组合使用）。
#   默认            : 铺展 f_raw=(1/V_h)J^T F 作为节点值，由弱式经质量矩阵组装（与采样不互相伴）。
#   IB_CONSISTENT=1 : 解 M f = V_h f_raw，使组装载荷 = J^T F（质量一致方案）。
#   IB_DIRECT_LOAD=1: 动量弱式去掉 ∫f·v 项，直接把 b_ib = V_h·f_stored 加到右端
#                     （J^T F 的等价直接载荷，省去质量矩阵求解）。
IB_CONSISTENT = os.environ.get("IB_CONSISTENT", "0").lower() not in ("0", "", "false", "no")
# IB_DIRECT_LOAD 默认开启：b_ib = V_h·f_stored 与采样算子互为伴随（推荐路径，
# 已验证 IPCS 稳定跑满 T=10 s）；旧的装配式载荷可用 IB_DIRECT_LOAD=0 复现。
IB_DIRECT_LOAD = os.environ.get("IB_DIRECT_LOAD", "1").lower() not in ("0", "", "false", "no")
if IB_CONSISTENT and IB_DIRECT_LOAD:
    raise ValueError("IB_CONSISTENT 与 IB_DIRECT_LOAD 不能同时开启（会重复处理 IB 载荷）")

# Define Solver
# SOLVER=chorin (默认) 或 SOLVER=ipcs，便于同一算例下的方法对比。
# 两个求解器的动量弱式现在使用同一符号约定（都含 -∫f·v 项），因此两种方法都直接
# 存放物理 IB 力 b1 的原值，无需任何 force_scale 类符号补偿（已移除）。
SOLVER = os.environ.get("SOLVER", config.get("nssolver", "chorin")).lower()
if SOLVER.startswith("ipcs"):
    ns_solver = IPCSSolver(V, Q, bcu, bcp, config["dt"], config["rho"], config["mu"],
                           ib_body_force=not IB_DIRECT_LOAD,grad_div=args.gamma)
    if MPI.COMM_WORLD.rank == 0:
        print("solver: IPCSSolver (incremental pressure correction)")
else:
    ns_solver = ChorinSolver(V, Q, bcu, bcp, config["dt"], config["rho"], config["mu"],
                             ib_body_force=not IB_DIRECT_LOAD,grad_div=args.gamma)
    if MPI.COMM_WORLD.rank == 0:
        print("solver: ChorinSolver (projection / fractional step)")

# 实验开关：FREEZE_SOLID=1 冻结固体坐标（约束残差≈0 → f≈0），
# 用于"纯流体、无固体反馈"对照实验。
FREEZE_SOLID = os.environ.get("FREEZE_SOLID", "0").lower() not in ("0", "", "false", "no")
# 实验开关：FREEZE_FORCE_AT=<t*>(秒)。到 t* 时冻结固体构型与 IB 力：之后固体
# 不再运动、持续施加冻结时刻的同一非零铺展力。用于区分"纯流体压力修正算子失稳"
# 与"固体运动-力更新-压力动态耦合失稳"两种机制。
FREEZE_FORCE_AT = os.environ.get("FREEZE_FORCE_AT", "")
_freeze_force_step = (
    int(round(float(FREEZE_FORCE_AT) / config["dt"])) if FREEZE_FORCE_AT else None
)

###########################################################################################################
##########################################  Structure  ####################################################
###########################################################################################################
# Turek FSI: circle (area tag 1, facet tag 3) + elastic tail (area tag 2)
turek_mesh_path = str(Path(args.mesh)/"turek_mesh.xdmf")
with dolfinx.io.XDMFFile(MPI.COMM_WORLD, turek_mesh_path, "r") as xdmf:
    structure = xdmf.read_mesh(name="mesh")
    structure.topology.create_connectivity(
        structure.topology.dim, structure.topology.dim - 1
    )
    cell_tags = xdmf.read_meshtags(structure, name="cell_tags")
    facet_tags = xdmf.read_meshtags(structure, name="facet_tags")

# 固体网格已是 CGS（cm）—— turek.geo 直接用 cm 建模，此处不再做 SI->CGS 缩放。

v_cg2_s = element(
    "Lagrange",
    structure.topology.cell_name(),
    config["force_order"],
    shape=(structure.geometry.dim,),
)
v_cg1_s = element(
    "Lagrange", structure.topology.cell_name(), 1, shape=(structure.geometry.dim,)
)
Vs = functionspace(structure, v_cg2_s)
Vs_io = functionspace(structure, v_cg1_s)

solid_coords = Function(Vs, name="solid_coords")
solid_coords_io = Function(Vs_io, name="solid_coords_io")
solid_force = Function(Vs, name="solid_force")
solid_force_io = Function(Vs_io, name="solid_force_io")
solid_velocity = Function(Vs, name="solid_velocity")

dVs = TestFunction(Vs)
mu_s = config["mu_s"]
lambda_s = config["lambda_s"]
beta = config["beta"]

# 圆柱系绳（弹簧）罚参数。论文(SI)给的是 kappa_s = 5.0e4 * Δx/Δt²，其中无量纲组
#   kappa_hat = kappa_s*Δt²/(ρΔx) 与单位制无关（论文取 5e4）。
# CGS(g,cm,s) 换算：kappa_s = kappa_hat * ρ * Δx/Δt²  [dyne/cm^4]
#   ρ=1 g/cm³、Δx=1.9219 cm、Δt=5e-5 s -> κ̂=5e4 ⇔ 3.84e13 dyne/cm^4；
#   但显式无质量 IB 耦合的预算里 κ̂≳2.5 就爆（实测 2.5 爆 / 1.0 稳），
#   故默认 κ̂=1.0（=7.69e8 dyne/cm^4；圆柱漂移 ~1e-3 cm，等效刚固）。
# PENALTY_MODE=beta 时改用 config["beta"] 固定值（旧行为）。
# 论文的 rigid penalty 力为 F = kappa*(psi - chi) + eta*(V - dchi/dt)（V=0 为静止目标）。
# 本实现默认只含弹性项（ETA_HAT=0，纯弹簧，即 eta=0 的特例）；ETA_HAT>0 时加入阻尼项
#   eta = ETA_HAT * ρ * Δx/Δt  [dyne*s/cm^4]，F_damp = -eta * dchi/dt。
PENALTY_MODE = os.environ.get("PENALTY_MODE", "paper").lower()
KAPPA_HAT = float(os.environ.get("KAPPA_HAT", "1.0"))
ETA_HAT = float(os.environ.get("ETA_HAT", "0.0"))
_dx = config["Lx"] / config["Nx"]
if PENALTY_MODE.startswith("paper"):
    beta = KAPPA_HAT * config["rho"] * _dx / config["dt"] ** 2
    if MPI.COMM_WORLD.rank == 0:
        print(f"penalty(paper form): kappa_hat={KAPPA_HAT:g} -> beta={beta:.6g} "
              f"dyne/cm^4  (dx={_dx:.6g} cm, dt={config['dt']:.6g} s)")
eta = ETA_HAT * config["rho"] * _dx / config["dt"]
if ETA_HAT > 0 and MPI.COMM_WORLD.rank == 0:
    print(f"tether damping: eta_hat={ETA_HAT:g} -> eta={eta:.6g} dyne*s/cm^4")

FF = grad(solid_coords)
J = det(FF)

# Penalty: fix circle boundary (facet tag 3), same as turtle head/tail fixation
X0 = SpatialCoordinate(structure)
dss = Measure("ds", domain=structure, subdomain_data=facet_tags)
dxx = Measure("dx", domain=structure, subdomain_data=cell_tags)
x_constraint = solid_coords[0] - X0[0]
y_constraint = solid_coords[1] - X0[1]
solid_constraint = as_vector((x_constraint, y_constraint))

# 固体本构：SOLID_LAW=svk（默认，论文的 Saint Venant–Kirchhoff）或 neo_hookean（旧默认）
# 论文(SI) mu_s=1e6 Pa -> CGS 1e7 dyne/cm²；lambda_s=8e6 Pa -> 8e7 dyne/cm²
# （1 Pa = 10 dyne/cm²）—— 见 configuration.py 的默认值。
SOLID_LAW = os.environ.get("SOLID_LAW", "svk").lower()
# 实验开关 BALL_STIFFNESS_FACTOR（默认 1）：圆柱区（tag 1）弹性模量放大系数。
# 论文的圆柱是 immersed rigid structure（纯罚力、无弹性应力）；本 demo 用"弹性盘+系绳"
# 近似。实测圆柱残余变形主要来自其自身弹性（κ̂ 0.25→1.0 只降 ~20%），故提供此开关把
# 圆柱弹硬（×10 稳定、×100 会超出显式无质量耦合的刚度预算而爆）。
BALL_STIFF = float(os.environ.get("BALL_STIFFNESS_FACTOR", "1.0"))
if BALL_STIFF != 1.0 and MPI.COMM_WORLD.rank == 0:
    print(f"ball stiffness factor: {BALL_STIFF:g} (cylinder elastic moduli x{BALL_STIFF:g})")
if SOLID_LAW.startswith("svk"):
    # S = lambda_s*tr(E)*I + 2*mu_s*E,  E = (F^T F - I)/2,  P = F·S
    # （二维平面应变：E_33 = 0，故用三维 lambda_s 直接写面内分量）
    from ufl import tr as _tr
    _E = 0.5 * (dot(FF.T, FF) - Identity(gdim))
    _S = lambda_s * _tr(_E) * Identity(gdim) + 2.0 * mu_s * _E
    P_s = dot(FF, _S)
    if BALL_STIFF != 1.0:
        _S_ball = (lambda_s * BALL_STIFF) * _tr(_E) * Identity(gdim) \
            + 2.0 * (mu_s * BALL_STIFF) * _E
        P_s_ball = dot(FF, _S_ball)
    else:
        P_s_ball = P_s
else:
    # Neo-Hookean: P = mu_s*(F - F^-T) + lambda_s*ln(J)*F^-T
    I1 = inner(FF, FF)
    P_iso = mu_s * J ** (-2.0 / 2.0) * (FF - (I1 / 2.0) * inv(FF).T)
    P_vol = lambda_s * ln(J) * inv(FF).T
    P_s = P_iso + P_vol
    P_s_ball = P_s

# Circle (facet tag 3, cell tag 1) is fixed via penalty; tail (cell tag 2) deforms freely
_L_expr = (
    -inner(P_s_ball, grad(dVs)) * dxx(1)
    - inner(P_s, grad(dVs)) * dxx(2)
    - beta * inner(solid_constraint, dVs) * dxx(1)
    #  - beta*inner(circum_constraint, dVs)*dss(3)
)
if ETA_HAT > 0:
    # 论文系绳的阻尼项 -eta*dchi/dt（V=0）：solid_velocity 为本步插值得到的固体速度
    _L_expr = _L_expr - eta * inner(solid_velocity, dVs) * dxx(1)
L_hat = form(_L_expr)
# dolfinx 0.10: create_vector 需要函数空间，而不是 Form
b1 = create_vector(Vs)

###########################################################################################################
##########################################  Interaction  ##################################################
###########################################################################################################
from afsic import IBMesh, IBInterpolation

ibmesh = IBMesh(
    0.0,
    config["Lx"],
    0.0,
    config["Ly"],
    config["Nx"],
    config["Ny"],
    config["velocity_order"],
)
ib_interpolation = IBInterpolation(ibmesh)
coords_bg = Function(V)
coords_bg.interpolate(lambda x: np.array([x[0], x[1]]))
solid_coords.interpolate(lambda x: np.array([x[0], x[1]]))
ibmesh.build_map(coords_bg._cpp_object)
ib_interpolation.evaluate_current_points(solid_coords._cpp_object)

# 实验开关（IB_CONSISTENT / IB_DIRECT_LOAD 已在本文件上方、求解器创建前定义）：
#  * IB_CONSISTENT=1：解 M f = V_h f_raw（质量矩阵求解不做任何边界条件处理，全局 SPD
#    问题），使弱式组装载荷 = J^T F，与速度采样算子 J 互为伴随。
#  * IB_DIRECT_LOAD=1：动量弱式不含 ∫f·v 项（ib_body_force=False），由求解器在 lifting
#    之后、set_bc 之前把 b_ib = V_h·f_stored 加到右端 owned 自由度。
if IB_CONSISTENT or IB_DIRECT_LOAD:
    _hx = config["Lx"] / (config["velocity_order"] * config["Nx"])
    _hy = config["Ly"] / (config["velocity_order"] * config["Ny"])
    _Vh = _hx * _hy
    if MPI.COMM_WORLD.rank == 0:
        _mode = ("mass-consistent (M f = V_h f_raw)" if IB_CONSISTENT
                 else "direct load (b_ib = V_h*f_stored)")
        print(f"IB load fix: {_mode} enabled (V_h={_Vh:g})")
if IB_CONSISTENT:
    _A_mass = assemble_matrix(form(inner(TrialFunction(V), TestFunction(V)) * dx))
    _A_mass.assemble()
    _ksp_mass = PETSc.KSP().create(mesh.comm)
    _ksp_mass.setOperators(_A_mass)
    _ksp_mass.setType(PETSc.KSP.Type.CG)
    _ksp_mass.getPC().setType(PETSc.PC.Type.JACOBI)
    _ksp_mass.setTolerances(rtol=1e-10, atol=1e-300)
    _b_ib = create_vector(V)
if IB_DIRECT_LOAD:
    _b_direct = create_vector(V)
    ns_solver.ib_load = _b_direct  # 求解器在 lifting 后、set_bc 前将其加入动量右端


# MPI-safe diagnostics, checkpoint/restart and direct material-point sampling.
from dolfinx import geometry
from basix import CellType as BasixCellType, topology as basix_topology
for i in (1,2,3):
 k=getattr(ns_solver,'solver'+str(i));k.setType('bcgs' if i==1 else 'cg')
 pc=k.getPC()
 if i<3:pc.setType('hypre');pc.setHYPREType('boomeramg')
 else:pc.setType('jacobi')
 k.setTolerances(rtol=1e-9,atol=1e-12,max_it=1000);k.setErrorIfNotConverged(True)
log.set_log_level(log.LogLevel.WARNING)
owned=Vs.dofmap.index_map.size_local
vowned=V.dofmap.index_map.size_local
ref=Vs.tabulate_dof_coordinates().copy();fluid_ref=V.tabulate_dof_coordinates().copy()
cells=np.arange(structure.topology.index_map(tdim).size_local,dtype=np.int32)
tail_cells=cell_tags.find(2);tail_cells=tail_cells[tail_cells<len(cells)]
ball_cells=cell_tags.find(1);ball_cells=ball_cells[ball_cells<len(cells)]
assert comm.allreduce(len(tail_cells),op=MPI.SUM)>0 and comm.allreduce(len(ball_cells),op=MPI.SUM)>0
ball_nodes=np.unique(np.concatenate([Vs.dofmap.cell_dofs(c) for c in ball_cells])) if len(ball_cells) else np.zeros(0,dtype=np.int32)
ball_nodes=ball_nodes[ball_nodes<owned]
jpoints=np.array([[0,0],[1,0],[0,1],[.5,0],[0,.5],[.5,.5],[1/3,1/3]])
jexpr=dolfinx.fem.Expression(det(FF),jpoints)
volform=form(det(FF)*dxx(2));vol0=comm.allreduce(assemble_scalar(form(1*dxx(2))),op=MPI.SUM)
divform=form(div(ns_solver.u_)**2*dx)
# Exact material point A, rather than averaging the entire free edge.
A=np.array([[60.,20.,0.]])
tree=geometry.bb_tree(structure,tdim,entities=cells);candidates=geometry.compute_collisions_points(tree,A)
hits=geometry.compute_colliding_cells(structure,candidates,A)
acell=hits.links(0);owner=comm.allreduce(comm.rank if len(acell) else comm.size,op=MPI.MIN)
assert owner<comm.size,'Tip material point not in mesh'
def tip():
 q=solid_coords.eval(A,np.array([acell[0]],dtype=np.int32)).reshape(-1,2)[0,:2] if comm.rank==owner else None
 return np.asarray(comm.bcast(q,root=owner))-A[0,:2]
# Measure actual marker gaps on each P2 triangular edge.
cdofs=np.array([Vs.dofmap.cell_dofs(int(c)) for c in cells],dtype=np.int32).reshape(-1,6)
edges=np.asarray(basix_topology(BasixCellType.triangle)[1])
segments=np.asarray([[a,3+i] for i,(a,b) in enumerate(edges)]+[[3+i,b] for i,(a,b) in enumerate(edges)])
for i,(a,b) in enumerate(edges):
 assert np.allclose(ref[cdofs[:,3+i]],.5*(ref[cdofs[:,a]]+ref[cdofs[:,b]])), 'Unexpected P2 midpoint ordering'
state={'chi':solid_coords,'solid_velocity':solid_velocity,'solid_force':solid_force,'u':ns_solver.u_,'u_n':ns_solver.u_n,'p':ns_solver.p_,'f':ns_solver.f}
for name in ('u_n1','u_s','phi'):
 if hasattr(ns_solver,name):state[name]=getattr(ns_solver,name)
signature=json.dumps({k:v for k,v in vars(args).items() if k not in ('out','steps','checkpoint_every','diagnostic_every')},sort_keys=True)
step0=0;pointer=out/'latest_checkpoint.json'
if pointer.exists():
 info=json.loads(pointer.read_text());assert info['signature']==signature and info['ranks']==comm.size
 cp=np.load(out/info['directory']/f'rank_{comm.rank:04d}.npz')
 assert np.array_equal(cp['reference'],ref),'Partition changed on restart'
 for key,field in state.items():field.x.array[:]=cp[key];field.x.scatter_forward()
 _b_direct.array[:]=cp['direct'];ns_solver._first_step=bool(cp['first_step']);step0=info['step']
ib_interpolation.evaluate_current_points(solid_coords._cpp_object)
def atomic(path,obj):
 tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2));tmp.replace(path)
def checkpoint(n):
 folder=out/f'checkpoint_{n:08d}'
 if comm.rank==0:folder.mkdir(exist_ok=True)
 comm.barrier()
 data={k:f.x.array.copy() for k,f in state.items()};data.update(reference=ref,direct=_b_direct.array.copy(),first_step=ns_solver._first_step)
 tmp=folder/f'rank_{comm.rank:04d}.tmp'
 with tmp.open('wb') as f:np.savez_compressed(f,**data)
 tmp.replace(folder/f'rank_{comm.rank:04d}.npz');comm.barrier()
 if comm.rank==0:
  info=dict(step=n,time=n*args.dt,ranks=comm.size,directory=folder.name,signature=signature)
  atomic(pointer,info);atomic(out/'status.json',dict(info,complete=n>=config['num_steps'],state='complete' if n>=config['num_steps'] else 'segment_complete'))
  # Retain two complete checkpoints to bound disk use on the fine grids.
  import shutil
  for old in sorted(out.glob('checkpoint_*'))[:-2]:shutil.rmtree(old)
def snapshot(n):
 data=dict(reference=ref[:owned],current=solid_coords.x.array.reshape(-1,2)[:owned],fluid_points=fluid_ref[:vowned,:2],velocity=ns_solver.u_.x.array.reshape(-1,2)[:vowned])
 parts=comm.gather(data,root=0)
 if comm.rank==0:
  np.savez_compressed(out/f'snapshot_{n:08d}.npz',time=n*args.dt,**{k:np.concatenate([p[k] for p in parts]) for k in data})
end=min(config['num_steps'],step0+args.steps) if args.steps else config['num_steps']
started=time.monotonic();fields=None;csvpath=out/'metrics.csv'
print('START',comm.rank,step0,end,flush=True)
for step in range(step0,end):
 inlet_velocity.update(step*args.dt);u_inlet_func.interpolate(inlet_velocity);u_inlet_func.x.scatter_forward()
 ns_solver.solve_one_step()
 ib_interpolation.fluid_to_solid(ns_solver.u_._cpp_object,solid_velocity._cpp_object);solid_velocity.x.scatter_forward()
 # Power pairing uses the force actually supplied to this fluid step.
 ps=comm.allreduce(float(np.dot(solid_force.x.array[:2*owned],solid_velocity.x.array[:2*owned])),op=MPI.SUM)
 pf=comm.allreduce(float(_Vh*np.dot(ns_solver.f.x.array[:2*vowned],ns_solver.u_.x.array[:2*vowned])),op=MPI.SUM)
 solid_coords.x.array[:2*owned]+=args.dt*solid_velocity.x.array[:2*owned];solid_coords.x.scatter_forward()
 ib_interpolation.evaluate_current_points(solid_coords._cpp_object)
 with b1.localForm() as loc:loc.set(0)
 assemble_vector(b1,L_hat);b1.ghostUpdate(addv=PETSc.InsertMode.ADD,mode=PETSc.ScatterMode.REVERSE)
 solid_force.x.array[:2*owned]=b1.array[:2*owned];solid_force.x.scatter_forward()
 ib_interpolation.solid_to_fluid(ns_solver.f._cpp_object,solid_force._cpp_object);ns_solver.f.x.scatter_forward()
 ns_solver.f.x.petsc_vec.copy(result=_b_direct);_b_direct.scale(_Vh)
 n=step+1
 if n==1 or n%args.diagnostic_every==0 or n==end:
  js=jexpr.eval(structure,tail_cells)
  jmin=comm.allreduce(float(js.min()) if js.size else float('inf'),op=MPI.MIN);jmax=comm.allreduce(float(js.max()) if js.size else -float('inf'),op=MPI.MAX)
  area=comm.allreduce(float(assemble_scalar(volform)),op=MPI.SUM)
  dtip=tip();cur=solid_coords.x.array.reshape(-1,2)
  drift=comm.allreduce(float(np.linalg.norm(cur[ball_nodes]-ref[ball_nodes,:2],axis=1).max()) if len(ball_nodes) else 0.,op=MPI.MAX)
  vmax=comm.allreduce(float(np.linalg.norm(ns_solver.u_.x.array[:2*vowned].reshape(-1,2),axis=1).max()) if vowned else 0.,op=MPI.MAX)
  gap=np.linalg.norm(cur[cdofs[:,segments[:,0]]]-cur[cdofs[:,segments[:,1]]],axis=2)
  mfac=comm.allreduce(float(gap.max())/min(_hx,_hy) if gap.size else 0.,op=MPI.MAX)
  # Tether reaction is a proxy, not a surface-traction drag/lift measurement.
  reaction=comm.allreduce(solid_force.x.array[:2*owned].reshape(-1,2).sum(axis=0),op=MPI.SUM)
  row=dict(step=n,time=n*args.dt,tip_dx_cm=float(dtip[0]),tip_dy_cm=float(dtip[1]),tail_area_cm2=area,tail_area_change_pct=100*(area/vol0-1),J_min=jmin,J_max=jmax,cylinder_drift_max_cm=drift,max_speed_cm_s=vmax,CFL=vmax*args.dt/min(_hx,_hy),MFAC_segment_max=mfac,fluid_div_L2=float(np.sqrt(comm.allreduce(assemble_scalar(divform),op=MPI.SUM))),IB_force_x_dyn_per_cm=float(reaction[0]),IB_force_y_dyn_per_cm=float(reaction[1]),power_residual=abs(ps-pf)/max(abs(ps),abs(pf),1e-30),elapsed_segment_s=time.monotonic()-started)
  for i in (1,2,3):row['ksp'+str(i)]=int(getattr(ns_solver,'solver'+str(i)).getConvergedReason())
  valid=all(np.isfinite(v) for v in row.values()) and jmin>.2 and abs(row['tail_area_change_pct'])<20 and drift<.5 and vmax<2e4
  if comm.rank==0:
   exists=csvpath.exists()
   with csvpath.open('a') as f:
    w=csv.DictWriter(f,fieldnames=list(row));
    if not exists:w.writeheader()
    w.writerow(row)
   print(json.dumps(row),flush=True)
  if not valid:
   snapshot(n)
   if comm.rank==0:atomic(out/'failure.json',dict(reason='diagnostic screen',metrics=row))
   raise RuntimeError('Diagnostic screening failed; prior checkpoints retained')
 if n%args.checkpoint_every==0 or n==end:checkpoint(n)
 if n==1 or n%max(1,round(.5/args.dt))==0 or n==end:snapshot(n)
