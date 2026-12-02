
import os

from mpi4py import MPI
from petsc4py import PETSc

from dolfinx.fem import Constant, Function, form
from dolfinx.fem.petsc import (assemble_matrix, assemble_vector, apply_lifting,
                               create_vector, set_bc)
from ufl import (TestFunction, TrialFunction,
                 div, dot, ds, dx, inner, lhs, nabla_grad, grad, rhs, conditional, gt)

# 实验开关：NO_CONVECTION=1 关闭对流项；CHORIN_VISC_CN=1 粘性改用 Crank-Nicolson（默认 BE）
_NO_CONVECTION = os.environ.get("NO_CONVECTION", "0").lower() not in ("0", "", "false", "no")
_VISC_CN = os.environ.get("CHORIN_VISC_CN", "0").lower() not in ("0", "", "false", "no")


# Solver
class ChorinSolver:

    def __init__(self, V, Q, bcu, bcp, dt_raw, rho_raw, mu_raw, drag=None,
                 ib_body_force=True, grad_div=0.0, incremental_pressure=False,
                 convection_scale=1.0, skew_convection=False, check_convergence=False):
        """Chorin projection solver.

        The defaults reproduce the non-incremental Chorin projection of the paper
        (Algorithm 1): backward Euler, explicit convection rho (u^n . grad) u^n,
        implicit viscosity, optional grad-div.

        Options used only by the experimental aortic-valve variant (semilunar_valve):
        incremental_pressure : bool, default False
            Incremental pressure correction (p^n in the momentum step, increment solve).
        convection_scale : float, default 1.0
            Factor on the convective term (0 switches it off).
        skew_convection : bool, default False
            Semi-implicit skew-symmetric convection; the momentum matrix is
            reassembled every step and solved with GMRES.
        check_convergence : bool, default False
            Raise RuntimeError if any of the three linear solves diverges.
        set_brinkman_penalty(mask, rate)
            Adds an implicit stationary-wall drag rho*rate*mask*u to the momentum step.

        ib_body_force : bool, default True
            True  —— 动量弱式包含 IB 体力项 -∫f·v（原有行为）。
            False —— 省略该弱式项，改由调用方通过 ``self.ib_load`` 每步提供一个
                     "已装配、已含符号"的 IB 载荷 PETSc 向量（直接载荷模式，
                     对应 main.py 的 IB_DIRECT_LOAD；两种方式不得同时使用）。
        grad_div : float, default 0.0
            Grad-div 稳定化系数 gamma >= 0：> 0 时预测步弱式增加一致的
            gamma (div u, div v) 项（隐式，进 A1）。默认 0 = 原格式。
        """
        self.bcu = bcu
        self.bcp = bcp

        self.V = V
        self.Q = Q

        u = TrialFunction(V)
        v = TestFunction(V)
        p = TrialFunction(Q)
        q = TestFunction(Q)
        
        mesh = V.mesh
        self.mesh = mesh
        self._dt = dt_raw  # store raw dt for direct forcing
        self.grad_div = grad_div
        self._skew_convection = skew_convection
        self._check_convergence = check_convergence

        k = Constant(mesh, PETSc.ScalarType(dt_raw))
        mu = Constant(mesh, PETSc.ScalarType(mu_raw))
        rho = Constant(mesh, PETSc.ScalarType(rho_raw))

        u_n = Function(V,name = "u_n")
        u_ = Function(V,name = "u_")
        p_n = Function(Q,name = "p_n")
        p_ = Function(Q,name = "p_")
        f = Function(V,name="force")


        # Define the variational problem for the first step
        F1 = rho * dot((u - u_n) / k, v) * dx
        if _NO_CONVECTION:
            pass
        elif skew_convection:
            F1 += 0.5 * rho * convection_scale * (
                inner(dot(grad(u), u_n), v) - inner(dot(grad(v), u_n), u)) * dx
        elif convection_scale == 1.0:
            F1 += rho * inner(dot(grad(u_n), u_n), v)*dx
        elif convection_scale != 0:
            F1 += rho * convection_scale * inner(dot(grad(u_n), u_n), v) * dx
        if _VISC_CN:
            F1 += 0.5 * mu * inner(grad(u + u_n), grad(v)) * dx
        else:
            F1 += inner(mu * grad(u), grad(v)) * dx
        if grad_div:
            # grad-div 稳定化：gamma (div u, div v)（只含试探函数 u，进 A1）
            F1 += Constant(mesh, PETSc.ScalarType(grad_div)) * div(u) * div(v) * dx
        if ib_body_force:
            F1 -= inner(f, v) * dx
        if drag is not None:
            # Implicit linear damping: adds drag * u to the momentum LHS.
            F1 += dot(drag * u, v) * dx
        if incremental_pressure:
            F1 += inner(grad(p_n), v) * dx
        self._momentum_lhs = lhs(F1)
        self._trial_velocity = u
        self._test_velocity = v
        self._rho = rho
        a1 = form(self._momentum_lhs)
        L1 = form(rhs(F1))

        A1 = assemble_matrix(a1, bcs=bcu)
        A1.assemble()
        b1 = create_vector(V)

        # Define variational problem for step 2
        a2 = form(dot(grad(p), grad(q)) * dx)
        pressure_rhs = dot(-(rho / k) * div(u_), q) * dx
        if incremental_pressure:
            pressure_rhs += dot(grad(p_n), grad(q)) * dx
        L2 = form(pressure_rhs)
        A2 = assemble_matrix(a2, bcs=bcp)
        A2.assemble()
        b2 = create_vector(Q)

        # Define variational problem for step 3
        a3 = form(dot(u, v) * dx)
        correction_pressure = p_ - p_n if incremental_pressure else p_
        L3 = form(dot(u_, v) * dx - (k / rho) *
                  dot(grad(correction_pressure), v) * dx)
        A3 = assemble_matrix(a3, bcs=bcu)
        A3.assemble()
        b3 = create_vector(V)

        # Solver for step 1
        solver1 = PETSc.KSP().create(mesh.comm)
        solver1.setOperators(A1)
        solver1.setType(PETSc.KSP.Type.GMRES if skew_convection else PETSc.KSP.Type.BCGS)
        if skew_convection:
            solver1.setTolerances(rtol=1.e-8, max_it=200)
            solver1.setGMRESRestart(50)
        pc1 = solver1.getPC()
        pc1.setType(PETSc.PC.Type.HYPRE)
        pc1.setHYPREType("boomeramg")
        if mesh.comm.size > 1 and skew_convection:
            pc1.setType(PETSc.PC.Type.BJACOBI)

        # MOMENTUM_LU=1：动量预测步改用直接法（preonly + LU，优先 MUMPS）。
        # grad-div 项使迭代法收敛很慢，2D 算例建议开启。
        if os.environ.get("MOMENTUM_LU", "0").lower() not in ("0", "", "false", "no"):
            solver1.setType(PETSc.KSP.Type.PREONLY)
            pc1.setType(PETSc.PC.Type.LU)
            try:
                pc1.setFactorSolverType("mumps")
            except Exception:
                pass

        # Solver for step 2
        solver2 = PETSc.KSP().create(mesh.comm)
        solver2.setOperators(A2)
        solver2.setType(PETSc.KSP.Type.BCGS)
        pc2 = solver2.getPC()
        pc2.setType(PETSc.PC.Type.HYPRE)
        pc2.setHYPREType("boomeramg")

        # Solver for step 3
        solver3 = PETSc.KSP().create(mesh.comm)
        solver3.setOperators(A3)
        solver3.setType(PETSc.KSP.Type.CG)
        pc3 = solver3.getPC()
        pc3.setType(PETSc.PC.Type.SOR)

        self.a1 = a1
        self.a2 = a2
        self.a3 = a3

        self.b1 = b1
        self.b2 = b2
        self.b3 = b3
        self.L1 = L1
        self.L2 = L2
        self.L3 = L3
        self.solver1 = solver1
        self.solver2 = solver2
        self.solver3 = solver3

        self.u_n = u_n
        self.u_ = u_
        self.p_ = p_
        self.p_n = p_n
        self.f = f
        # 直接载荷接口（默认 None）：由调用方每步提供一个已装配、已含符号的 IB 载荷
        # PETSc 向量（与 b1 同布局）。在 lifting 之后、set_bc 之前加到动量右端 owned
        # 自由度（每个全局自由度只加一次；f 经全局 gather/scatter 已完整，此处不得
        # 再做反向 ghost 累加）。需配合 ib_body_force=False 使用，否则重复计入。
        self.ib_load = None
        self._momentum_matrix = A1

    def set_brinkman_penalty(self, mask, rate):
        """Add implicit stationary-wall drag rho*rate*mask*u to the momentum step."""
        if rate < 0:
            raise ValueError("Brinkman rate must be nonnegative")
        self.a1 = form(self._momentum_lhs + self._rho * rate * conditional(gt(mask, 0.5), 1.0, 0.0)
                       * inner(self._trial_velocity, self._test_velocity) * dx)
        self._momentum_matrix.zeroEntries()
        assemble_matrix(self._momentum_matrix, self.a1, bcs=self.bcu)
        self._momentum_matrix.assemble()
        self.solver1.setOperators(self._momentum_matrix)

    def _check(self, solver, name):
        if self._check_convergence and solver.getConvergedReason() < 0:
            raise RuntimeError(f"Chorin {name} failed: reason={solver.getConvergedReason()}, "
                               f"iterations={solver.getIterationNumber()}, residual={solver.getResidualNorm()}")

    def solve_one_step(self):
        # Step 1: Tentative velocity step
        if self._skew_convection:
            self._momentum_matrix.zeroEntries()
            assemble_matrix(self._momentum_matrix, self.a1, bcs=self.bcu)
            self._momentum_matrix.assemble()
            self.solver1.setOperators(self._momentum_matrix)
        with self.b1.localForm() as loc_1:
            loc_1.set(0)
        assemble_vector(self.b1, self.L1)
        apply_lifting(self.b1, [self.a1], [self.bcu])
        self.b1.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES,
                            mode=PETSc.ScatterMode.REVERSE)
        if self.ib_load is not None:
            self.b1.axpy(1.0, self.ib_load)
        set_bc(self.b1, self.bcu)
        self.solver1.solve(self.b1, self.u_.x.petsc_vec)
        self._check(self.solver1, "step 1")
        self.u_.x.scatter_forward()

        # Step 2: Pressure corrrection step
        with self.b2.localForm() as loc_2:
            loc_2.set(0)
        assemble_vector(self.b2, self.L2)
        apply_lifting(self.b2, [self.a2], [self.bcp])
        self.b2.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES,
                            mode=PETSc.ScatterMode.REVERSE)
        set_bc(self.b2, self.bcp)
        self.solver2.solve(self.b2, self.p_.x.petsc_vec)
        self._check(self.solver2, "step 2")
        self.p_.x.scatter_forward()


        # Step 3: Velocity correction step
        with self.b3.localForm() as loc_3:
            loc_3.set(0)
        assemble_vector(self.b3, self.L3)
        apply_lifting(self.b3, [self.a3], [self.bcu])
        self.b3.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES,
                            mode=PETSc.ScatterMode.REVERSE)
        set_bc(self.b3, self.bcu)
        self.solver3.solve(self.b3, self.u_.x.petsc_vec)
        self._check(self.solver3, "step 3")
        self.u_.x.scatter_forward()

        # Update variable with solution form this time step
        self.u_n.x.array[:] = self.u_.x.array[:]
        self.p_n.x.array[:] = self.p_.x.array[:]

    def solve_one_step_df(self, solid_dofs, bs, force_multiplier=1.0):
        """Direct Forcing: 经典算法——每步重新计算力，不累加。

        Algorithm (per time step):
          1. Step 1a: solve with f=0 → ũ (natural tentative velocity)
          2. Compute f = -force_multiplier * ũ/dt at solid DOFs
          3. Step 1b: re-solve Step 1 with f → corrected u*
          4. Steps 2-3: pressure correction + velocity correction → u, p
          5. Velocity correction: u[solid] = 0 (ensures no-slip)
          6. u_n = u (carries solid=0 to next step via convection)

        Parameters
        ----------
        solid_dofs : np.ndarray (int32)
            局部 DOF 索引 (block 索引, 不是分量索引)。
        bs : int
            Block size (gdim)。
        force_multiplier : float
            力放大系数。>1 增强固体对流体的影响。默认 1.0。

        Returns
        -------
        list [drag_raw, lift_raw]
            Σ ũ at solid DOFs (before division by dt/dV).
        """
        dt_val = self._dt

        # ---- Step 1a: solve WITHOUT body force → get natural ũ ----
        self.f.x.array[:] = 0.0
        self.f.x.scatter_forward()
        with self.b1.localForm() as loc:
            loc.set(0)
        assemble_vector(self.b1, self.L1)
        apply_lifting(self.b1, [self.a1], [self.bcu])
        self.b1.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES,
                            mode=PETSc.ScatterMode.REVERSE)
        set_bc(self.b1, self.bcu)
        self.solver1.solve(self.b1, self.u_.x.petsc_vec)
        self.u_.x.scatter_forward()

        # ---- Compute fresh force: f = -ũ/dt (classic DF, no relaxation) ----
        u_arr = self.u_.x.array
        self.f.x.array[:] = 0.0
        f_arr = self.f.x.array
        force_sum = [0.0, 0.0]
        for dof in solid_dofs:
            for d in range(bs):
                idx = dof * bs + d
                f_arr[idx] = -force_multiplier * u_arr[idx] / dt_val
                force_sum[d] += u_arr[idx]
        self.f.x.scatter_forward()

        # ---- Step 1b: re-solve WITH force → corrected u* ----
        with self.b1.localForm() as loc:
            loc.set(0)
        assemble_vector(self.b1, self.L1)
        apply_lifting(self.b1, [self.a1], [self.bcu])
        self.b1.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES,
                            mode=PETSc.ScatterMode.REVERSE)
        set_bc(self.b1, self.bcu)
        self.solver1.solve(self.b1, self.u_.x.petsc_vec)
        self.u_.x.scatter_forward()

        # ---- Steps 2-3: pressure correction + velocity correction ----
        with self.b2.localForm() as loc:
            loc.set(0)
        assemble_vector(self.b2, self.L2)
        apply_lifting(self.b2, [self.a2], [self.bcp])
        self.b2.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES,
                            mode=PETSc.ScatterMode.REVERSE)
        set_bc(self.b2, self.bcp)
        self.solver2.solve(self.b2, self.p_.x.petsc_vec)
        self.p_.x.scatter_forward()

        with self.b3.localForm() as loc:
            loc.set(0)
        assemble_vector(self.b3, self.L3)
        apply_lifting(self.b3, [self.a3], [self.bcu])
        self.b3.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES,
                            mode=PETSc.ScatterMode.REVERSE)
        set_bc(self.b3, self.bcu)
        self.solver3.solve(self.b3, self.u_.x.petsc_vec)
        self.u_.x.scatter_forward()

        # ---- Direct velocity correction: u[solid] = 0 ----
        # Applied after Step 3 to ensure final velocity respects the solid.
        u_arr = self.u_.x.array
        for dof in solid_dofs:
            for d in range(bs):
                u_arr[dof * bs + d] = 0.0

        # Update previous time step
        self.u_n.x.array[:] = self.u_.x.array[:]
        self.p_n.x.array[:] = self.p_.x.array[:]

        return force_sum  # (drag_raw, lift_raw) = Σ ũ / dt * dV