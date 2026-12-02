import os
import time

from petsc4py import PETSc

from dolfinx.fem import (Constant, Function, form, set_bc)
from dolfinx.fem.petsc import (apply_lifting, assemble_matrix, assemble_vector,
                               create_vector, create_matrix)
from ufl import (FacetNormal, TestFunction, TrialFunction,
                 div, dot, ds, dx, inner, lhs, grad, nabla_grad, rhs)

# 实验开关：NO_CONVECTION=1 关闭对流项；IPCS_VISC_BE=1 粘性改用隐式欧拉（默认 CN）
_NO_CONVECTION = os.environ.get("NO_CONVECTION", "0").lower() not in ("0", "", "false", "no")
_VISC_BE = os.environ.get("IPCS_VISC_BE", "0").lower() not in ("0", "", "false", "no")
# KSP_MONITOR=1: 每步检查三个线性求解器的收敛原因/迭代数，失败立即打印
# KSP_STRICT=1 : 不收敛时直接报错（PETSc 异常）而不是静默继续
_KSP_MONITOR = os.environ.get("KSP_MONITOR", "0").lower() not in ("0", "", "false", "no")
_KSP_STRICT = os.environ.get("KSP_STRICT", "0").lower() not in ("0", "", "false", "no")
_KSP_STATE = {"step": 0, "fails": {}, "maxit": {}}
# IPCS_KSP_CHORIN=1: 线性求解策略对齐 ChorinSolver（动量 HYPRE、压力 BCGS+HYPRE）
_KSP_CHORIN = os.environ.get("IPCS_KSP_CHORIN", "0").lower() not in ("0", "", "false", "no")
# IPCS_NO_LAG=1: 消融实验——预测步去掉滞后压力项 -div(p_)（其余不变）
_NO_LAG = os.environ.get("IPCS_NO_LAG", "0").lower() not in ("0", "", "false", "no")

class IPCSSolver:
    def __init__(self, V, Q, bcu, bcp, dt_raw, rho_raw, mu_raw,
                 ds_p=None, p_traction=None, drag=None, ib_body_force=True,
                 grad_div=0.0, cache_static_momentum=False, verify_cached_matrix=False):
        """Incremental pressure-correction solver.

        Parameters
        ----------
        ib_body_force : bool, default True
            True  —— 动量弱式包含 -∫f·v 项（与 ChorinSolver 符号一致；调用方直接
                     存放物理力 b1 的原值即可，无需符号补偿）。
            False —— 省略该弱式项，改由调用方通过 ``self.ib_load`` 每步提供一个
                     "已装配、已含符号"的 IB 载荷 PETSc 向量（直接载荷模式，
                     对应 main.py 的 IB_DIRECT_LOAD；两种方式不得同时使用）。        ds_p : ufl.Measure, optional
            Measure on the pressure-Dirichlet open-boundary facets.  When
            supplied, ``p_traction`` is added explicitly to the momentum
            predictor so the remaining natural condition on those facets is
            the correct homogeneous viscous traction ``mu du/dn = 0``.
        p_traction : dolfinx.fem.Function or Constant, optional
            Known pressure datum ``p_bc(t)`` on the ``ds_p`` facets.  The
            caller must update its value every time step.
        grad_div : float, default 0.0
            Grad-div 稳定化系数 gamma >= 0：> 0 时预测步弱式增加一致的
            gamma (div u, div v) 项（隐式，进 A1）。默认 0 = 原格式。
        """
        self.bcu = bcu
        self.bcp = bcp
        self.p_traction = p_traction
        self.grad_div = grad_div
        # 第一步取 u^{-1} = u^0（AB2 外推在第一步退化为 u^0）
        self._first_step = True
        self.homogeneous_bcs = False
        
        self.V = V
        self.Q = Q
        
        mesh = V.mesh
        self.mesh = mesh
        k = Constant(mesh, PETSc.ScalarType(dt_raw))
        mu = Constant(mesh, PETSc.ScalarType(mu_raw)) 
        rho = Constant(mesh, PETSc.ScalarType(rho_raw))

        # Define trial and test functions
        u = TrialFunction(V)
        v = TestFunction(V)
        u_ = Function(V,name = "u")
        u_s = Function(V)
        u_n = Function(V)
        u_n1 = Function(V)
        p = TrialFunction(Q)
        q = TestFunction(Q)
        p_ = Function(Q,name = "p")
        phi = Function(Q)


        f = Function(V)
        F1 = rho / k * dot(u - u_n, v) * dx
        if not _NO_CONVECTION:
            # 对流项乘 rho（原实现漏了 rho；rho = 1 的算例结果不变）
            F1 += rho * inner(dot(1.5 * u_n - 0.5 * u_n1, 0.5 * nabla_grad(u + u_n)), v) * dx
        if _VISC_BE:
            F1 += mu * inner(grad(u), grad(v)) * dx
        else:
            F1 += 0.5 * mu * inner(grad(u + u_n), grad(v)) * dx
        if grad_div:
            # grad-div 稳定化：gamma (div u, div v)（只含试探函数 u，进 A1）
            F1 += Constant(mesh, PETSc.ScalarType(grad_div)) * div(u) * div(v) * dx
        if not _NO_LAG:
            F1 -= dot(p_, div(v)) * dx
        if ib_body_force:
            # 符号与 ChorinSolver 一致（-∫f·v）：调用方直接存放物理力 b1 的原值，
            # 无需任何 force_scale 类补偿（demo_402/423/424/425/336 已统一）。
            F1 -= dot(f, v) * dx
        if drag is not None:
            # Implicit linear damping: adds drag * u to the momentum LHS.
            # Used to make a fluid region behave like a porous/static medium.
            F1 += dot(drag * u, v) * dx
        if ds_p is not None:
            if p_traction is None:
                raise ValueError("p_traction must be given when ds_p is provided")
            n = FacetNormal(mesh)
            F1 += dot(p_traction * n, v) * ds_p
        a1 = form(lhs(F1))
        L1 = form(rhs(F1))
        self._static_momentum = None
        self._convection_matrix = None
        self._verify_cached_matrix = verify_cached_matrix
        self._cache_steps = 0
        if cache_static_momentum:
            if drag is not None:
                raise ValueError("Static momentum caching requires drag=None")
            static_form = rho / k * dot(u, v) * dx
            viscous_factor = 1.0 if _VISC_BE else 0.5
            static_form += viscous_factor * mu * inner(grad(u), grad(v)) * dx
            if grad_div:
                static_form += Constant(mesh, PETSc.ScalarType(grad_div)) * div(u) * div(v) * dx
            self._static_momentum = assemble_matrix(form(static_form), bcs=bcu)
            self._static_momentum.assemble()
            A1 = self._static_momentum.copy()
            if not _NO_CONVECTION:
                convection_form = 0.5 * rho * inner(dot(1.5*u_n-0.5*u_n1, nabla_grad(u)), v) * dx
                self._convection_form = form(convection_form)
                self._convection_matrix = create_matrix(self._convection_form)
        else:
            A1 = create_matrix(a1)
        b1 = create_vector(V)
        # Pressure update
        a2 = form(dot(grad(p), grad(q)) * dx)
        L2 = form(-rho / k * dot(div(u_s), q) * dx)
        A2 = assemble_matrix(a2, bcs=self.bcp)
        A2.assemble()
        b2 = create_vector(Q)
        # Velocity update
        a3 = form(rho * dot(u, v) * dx)
        L3 = form(rho * dot(u_s, v) * dx - k * dot(nabla_grad(phi), v) * dx)
        A3 = assemble_matrix(a3, bcs=self.bcu)
        A3.assemble()
        b3 = create_vector(V)

        # Solver for step 1
        solver1 = PETSc.KSP().create(mesh.comm)
        solver1.setOperators(A1)
        solver1.setType(PETSc.KSP.Type.BCGS)
        pc1 = solver1.getPC()
        pc1.setType(PETSc.PC.Type.JACOBI)

        # Solver for step 2
        solver2 = PETSc.KSP().create(mesh.comm)
        solver2.setOperators(A2)
        # 压力泊松系统对称正定，用 CG + BoomerAMG。
        # 注意（2026-10-01 定位）：PETSc 3.25.5 的 KSPMINRES 在该系统上会在 1 次
        # 迭代后以 reason=6 (KSP_CONVERGED_CG_CONSTRAINED) "收敛"并返回零解
        # （即使 PC=NONE 也如此；同一矩阵 CG/BCGS 结果一致且正确）。
        # 原来的 setType(MINRES) 会让压力修正静默失效（p_ 恒为 0），故改为 CG。
        solver2.setType(PETSc.KSP.Type.CG)
        pc2 = solver2.getPC()
        pc2.setType(PETSc.PC.Type.HYPRE)
        pc2.setHYPREType("boomeramg")

        # Solver for step 3
        solver3 = PETSc.KSP().create(mesh.comm)
        solver3.setOperators(A3)
        solver3.setType(PETSc.KSP.Type.CG)
        pc3 = solver3.getPC()
        pc3.setType(PETSc.PC.Type.SOR)

        if _KSP_CHORIN:
            # 对齐 ChorinSolver 的线性求解策略：动量 HYPRE、压力 BCGS+HYPRE
            pc1.setType(PETSc.PC.Type.HYPRE)
            pc1.setHYPREType("boomeramg")
            solver2.setType(PETSc.KSP.Type.BCGS)
            pc2.setType(PETSc.PC.Type.HYPRE)
            pc2.setHYPREType("boomeramg")

        # MOMENTUM_LU=1：动量预测步改用直接法（preonly + LU，优先 MUMPS）。
        # grad-div 项使迭代法收敛很慢，2D 算例建议开启。
        if os.environ.get("MOMENTUM_LU", "0").lower() not in ("0", "", "false", "no"):
            solver1.setType(PETSc.KSP.Type.PREONLY)
            pc1.setType(PETSc.PC.Type.LU)
            try:
                pc1.setFactorSolverType("mumps")
            except Exception:
                pass

        if _KSP_STRICT:
            for _ksp in (solver1, solver2, solver3):
                _ksp.setErrorIfNotConverged(True)
        
        self.solver1 = solver1
        self.solver2 = solver2
        self.solver3 = solver3
        self.u_ = u_
        self.u_s = u_s
        self.u_n = u_n
        self.u_n1 = u_n1
        self.p_ = p_
        self.phi = phi
        self.a1 = a1
        self.L1 = L1
        self.A1 = A1
        self.b1 = b1
        self.a2 = a2
        self.L2 = L2
        self.A2 = A2
        self.b2 = b2
        self.a3 = a3
        self.L3 = L3
        self.A3 = A3
        self.b3 = b3
        self.f = f
        # 直接载荷接口（默认 None）：由调用方每步提供一个已装配、已含符号的 IB 载荷
        # PETSc 向量（与 b1 同布局）。在 lifting 之后、set_bc 之前加到动量右端 owned
        # 自由度（每个全局自由度只加一次；f 经全局 gather/scatter 已完整，此处不得
        # 再做反向 ghost 累加）。需配合 ib_body_force=False 使用，否则重复计入。
        self.ib_load = None

    def solve_one_step(self):
        stage_start = time.monotonic()
        if self._first_step:
            # u^{-1} := u^0，使第一步的 AB2 外推速度等于 u^0（非零初速时才有影响）
            self.u_n1.x.array[:] = self.u_n.x.array
            self.u_n1.x.scatter_forward()
            self._first_step = False
        # Step 1: Tentative velocity step
        if self._static_momentum is None:
            self.A1.zeroEntries()
            assemble_matrix(self.A1, self.a1, bcs=self.bcu)
            self.A1.assemble()
        else:
            self._static_momentum.copy(result=self.A1)
            if self._convection_matrix is not None:
                self._convection_matrix.zeroEntries()
                assemble_matrix(self._convection_matrix, self._convection_form,
                                bcs=self.bcu, diag=0.0)
                self._convection_matrix.assemble()
                self.A1.axpy(1.0, self._convection_matrix,
                             structure=PETSc.Mat.Structure.SUBSET_NONZERO_PATTERN)
            self._cache_steps += 1
            if self._verify_cached_matrix and self._cache_steps == 3:
                reference_matrix = assemble_matrix(self.a1, bcs=self.bcu)
                reference_matrix.assemble()
                reference_norm = reference_matrix.norm()
                reference_matrix.axpy(-1.0, self.A1,
                                       structure=PETSc.Mat.Structure.DIFFERENT_NONZERO_PATTERN)
                relative_error = reference_matrix.norm() / max(reference_norm, 1e-100)
                reference_matrix.destroy()
                if self.mesh.comm.rank == 0:
                    print("CACHE_MATRIX_RELATIVE_ERROR", relative_error, flush=True)
                if relative_error > 1e-12:
                    raise RuntimeError("Cached momentum operator differs from full assembly")
        matrix_end = time.monotonic()
        with self.b1.localForm() as loc:
            loc.set(0)
        assemble_vector(self.b1, self.L1)
        if not self.homogeneous_bcs:
            apply_lifting(self.b1, [self.a1], [self.bcu])
        self.b1.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)
        if self.ib_load is not None:
            self.b1.axpy(1.0, self.ib_load)
        set_bc(self.b1, self.bcu)
        rhs_end = time.monotonic()
        self.solver1.solve(self.b1, self.u_s.x.petsc_vec)
        self.u_s.x.scatter_forward()
        momentum_end = time.monotonic()

        # Step 2: Pressure corrrection step
        with self.b2.localForm() as loc:
            loc.set(0)
        assemble_vector(self.b2, self.L2)
        if not self.homogeneous_bcs:
            apply_lifting(self.b2, [self.a2], [self.bcp])
        self.b2.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)
        set_bc(self.b2, self.bcp)
        self.solver2.solve(self.b2, self.phi.x.petsc_vec)
        self.phi.x.scatter_forward()

        if _NO_LAG:
            # 非增量模式：预测步无压力，phi 即本步全压，直接赋值
            # （不能累加，否则输出压力无物理意义）
            self.p_.x.array[:] = self.phi.x.array[:]
        else:
            self.p_.x.petsc_vec.axpy(1, self.phi.x.petsc_vec)
        self.p_.x.scatter_forward()
        pressure_end = time.monotonic()

        # Step 3: Velocity correction step
        # Applied to the full velocity field, so bcu must be imposed again;
        # otherwise the pressure-correction gradient destroys wall no-slip.
        with self.b3.localForm() as loc:
            loc.set(0)
        assemble_vector(self.b3, self.L3)
        if not self.homogeneous_bcs:
            apply_lifting(self.b3, [self.a3], [self.bcu])
        self.b3.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)
        set_bc(self.b3, self.bcu)
        self.solver3.solve(self.b3, self.u_.x.petsc_vec)
        self.u_.x.scatter_forward()

        self.last_timings = {
            'momentum_matrix_seconds': matrix_end-stage_start,
            'momentum_rhs_seconds': rhs_end-matrix_end,
            'momentum_solve_seconds': momentum_end-rhs_end,
            'pressure_step_seconds': pressure_end-momentum_end,
            'correction_step_seconds': time.monotonic()-pressure_end,
        }

        # Update variable with solution form this time step
        with self.u_.x.petsc_vec.localForm() as loc_, self.u_n.x.petsc_vec.localForm() as loc_n, self.u_n1.x.petsc_vec.localForm() as loc_n1:
            loc_n.copy(loc_n1)
            loc_.copy(loc_n)

        if _KSP_MONITOR:
            _KSP_STATE["step"] += 1
            rank = self.mesh.comm.rank
            for tag, ksp in (("momentum", self.solver1), ("pressure", self.solver2),
                             ("velocity", self.solver3)):
                reason = ksp.getConvergedReason()
                it = ksp.getIterationNumber()
                _KSP_STATE["maxit"][tag] = max(_KSP_STATE["maxit"].get(tag, 0), it)
                if reason < 0:
                    n = _KSP_STATE["fails"].get(tag, 0) + 1
                    _KSP_STATE["fails"][tag] = n
                    if rank == 0 and n <= 3:
                        print(f"[KSP-FAIL] step={_KSP_STATE['step']} {tag}: reason={reason} "
                              f"iters={it} res={ksp.getResidualNorm():.3e}", flush=True)
            if rank == 0 and _KSP_STATE["step"] % 500 == 0:
                print(f"[KSP] step={_KSP_STATE['step']} maxit={_KSP_STATE['maxit']} "
                      f"fails={_KSP_STATE['fails']}", flush=True)