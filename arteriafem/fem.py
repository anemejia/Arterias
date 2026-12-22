"""Ensamblaje P1, Newton-Raphson y control por CMOD o por desplazamiento."""
from dataclasses import dataclass, field
import math
import warnings
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .material import unit_elastic_matrix, principal_max


@dataclass
class StepResult:
    t: float
    target: float
    force: float           # factor de carga lambda = fuerza total [N] cuando f_ref suma 1 N
    cmod: float
    d_max: float
    mises_max: float
    iters: int


class Model:
    """Problema de elementos finitos 2D (plane_stress, plane_strain) o axisimetrico (axisym)."""

    def __init__(self, mesh, material, mode="plane_stress", thickness=1.0,
                 band_width="side"):
        assert mode in ("plane_stress", "plane_strain", "axisym")
        self.mesh, self.mat, self.mode = mesh, material, mode
        self.t = float(thickness)
        self.nv = 3 if mode == "plane_stress" else 4
        self.ndof = 2 * mesh.n_nodes
        self.Dhat = unit_elastic_matrix(mode, material.nu)
        self._build_B()
        A = mesh.areas()
        if np.any(A <= 0):
            raise ValueError("Hay triangulos con area no positiva")
        if band_width == "side":       # lado del cuadrado equivalente al elemento
            h = np.sqrt(2 * A) if mesh.nen == 3 else np.sqrt(A)
        elif band_width == "circle":   # diametro del circulo de igual area (ajusta COMSOL)
            h = np.sqrt(4 * A / math.pi)
        else:
            h = np.full_like(A, band_width)
        self.h = h[self.elem_of_qp]
        self.fixed = np.zeros(0, dtype=np.int64)     # GDL con valor cero
        self.prescribed = {}                          # GDL -> valor de referencia (control disp)
        self.f_ref = np.zeros(self.ndof)
        self.c_cmod = None
        self.P = None             # matriz de penalizacion de restricciones multipunto
        self.line_search = 4      # reducciones maximas del paso en la busqueda lineal (0 = sin)
        self.reset()

    # ---------------------------------------------------------------- geometria
    def _build_B(self):
        """Matrices B en cada punto de integracion (material point).
        P1: 1 punto (3 en axisimetria). Q1: 2x2 puntos de Gauss."""
        cells = self.mesh.tris
        nen = cells.shape[1]
        p = self.mesh.nodes[cells]                          # (M,nen,2)
        x, y = p[:, :, 0], p[:, :, 1]
        M = len(cells)
        shear = self.nv - 1
        axi = self.mode == "axisym"
        if nen == 3:
            A2 = (x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0])
            dNx = np.stack([y[:, 1] - y[:, 2], y[:, 2] - y[:, 0], y[:, 0] - y[:, 1]], 1) / A2[:, None]
            dNy = np.stack([x[:, 2] - x[:, 1], x[:, 0] - x[:, 2], x[:, 1] - x[:, 0]], 1) / A2[:, None]
            area = 0.5 * A2
            if axi:   # 3 puntos (exacta para cuadraticos): u_r/r y el peso r varian en el elemento
                Ls = np.array([[2 / 3, 1 / 6, 1 / 6], [1 / 6, 2 / 3, 1 / 6], [1 / 6, 1 / 6, 2 / 3]])
                qps = [(L, dNx, dNy, area / 3) for L in Ls]
            else:
                qps = [(np.full(3, 1 / 3), dNx, dNy, area)]
        else:
            g = 1 / math.sqrt(3)
            qps = []
            for xi, eta in [(-g, -g), (g, -g), (g, g), (-g, g)]:
                N = 0.25 * np.array([(1 - xi) * (1 - eta), (1 + xi) * (1 - eta),
                                     (1 + xi) * (1 + eta), (1 - xi) * (1 + eta)])
                dxi = 0.25 * np.array([-(1 - eta), (1 - eta), (1 + eta), -(1 + eta)])
                deta = 0.25 * np.array([-(1 - xi), -(1 + xi), (1 + xi), (1 - xi)])
                J11, J12 = x @ dxi, y @ dxi                  # dx/dxi, dy/dxi
                J21, J22 = x @ deta, y @ deta
                det = J11 * J22 - J12 * J21
                if np.any(det <= 0):
                    raise ValueError("Cuadrilatero con jacobiano no positivo")
                dNx = (J22[:, None] * dxi[None] - J12[:, None] * deta[None]) / det[:, None]
                dNy = (-J21[:, None] * dxi[None] + J11[:, None] * deta[None]) / det[:, None]
                qps.append((N, dNx, dNy, det))           # peso de Gauss = 1
        Bs, ws = [], []
        for N, dNx, dNy, wa in qps:
            B = np.zeros((M, self.nv, 2 * nen))
            B[:, 0, 0::2] = dNx
            B[:, 1, 1::2] = dNy
            B[:, shear, 0::2] = dNy
            B[:, shear, 1::2] = dNx
            if axi:
                rq = x @ N
                B[:, 2, 0::2] = N[None, :] / rq[:, None]
                ws.append(2 * math.pi * rq * wa)
            else:
                ws.append(self.t * wa)
            Bs.append(B)
        self.nq = len(qps)
        self.B = np.stack(Bs, 1).reshape(-1, self.nv, 2 * nen)
        self.w = np.stack(ws, 1).reshape(-1)
        edofs = np.stack([2 * cells + k for k in range(2)], 2).reshape(M, -1)   # [u0,v0,u1,v1,...]
        self.edofs = np.repeat(edofs, self.nq, axis=0)
        self.elem_of_qp = np.repeat(np.arange(M), self.nq)
        nd = 2 * nen
        self._rows = np.repeat(self.edofs, nd, axis=1).ravel()
        self._cols = np.tile(self.edofs, (1, nd)).ravel()

    # ---------------------------------------------------------------- condiciones
    def fix(self, nodes, comps=(0, 1)):
        d = np.concatenate([2 * np.asarray(nodes) + k for k in comps])
        self.fixed = np.unique(np.concatenate([self.fixed, d]))

    def rigid_connector(self, nodes, fix_x=False, fix_y=False, penalty=1e3):
        """Conector rigido sobre un segmento recto de nodos, horizontal o vertical (como el
        Rigid Connector de COMSOL).

        Los nodos se mueven como cuerpo rigido con giro libre alrededor del centro del
        segmento: en un segmento horizontal ux es igual en todos y uy lineal en x; en uno
        vertical uy es igual en todos y ux lineal en y. fix_x / fix_y prescriben en cero el
        desplazamiento del centro de rotacion. Se impone por penalizacion."""
        nodes = np.asarray(nodes)
        P = self.mesh.nodes[nodes]
        vertical = np.ptp(P[:, 1]) > np.ptp(P[:, 0])
        s_ax = 1 if vertical else 0          # coordenada a lo largo del segmento
        t_c = 0 if vertical else 1           # componente que varia linealmente (giro)
        a_c = 1 - t_c                        # componente igual en todos (traslacion axial)
        x = P[:, s_ax]
        o = np.argsort(x)
        nodes, x = nodes[o], x[o]
        a, b = nodes[0], nodes[-1]
        xa, xb, xc = x[0], x[-1], 0.5 * (x[0] + x[-1])
        L = xb - xa
        rows = []

        def row(entries):
            r = np.zeros(self.ndof)
            for dof, v in entries:
                r[dof] += v
            rows.append(r)
        for n in nodes[1:]:
            row([(2 * n + a_c, 1.0), (2 * a + a_c, -1.0)])
        for n, xi in zip(nodes[1:-1], x[1:-1]):
            row([(2 * n + t_c, 1.0), (2 * a + t_c, -(xb - xi) / L), (2 * b + t_c, -(xi - xa) / L)])
        for comp, on in ((0, fix_x), (1, fix_y)):
            if not on:
                continue
            if comp == a_c:
                row([(2 * a + comp, 1.0)])
            else:
                row([(2 * a + comp, (xb - xc) / L), (2 * b + comp, (xc - xa) / L)])
        G = sp.csr_matrix(np.array(rows))
        kref = self._Eref() * self.t * penalty
        Pm = (G.T @ G) * kref
        self.P = Pm.tocsr() if self.P is None else (self.P + Pm).tocsr()

    def prescribe(self, nodes, comp, value):
        for n in np.atleast_1d(nodes):
            self.prescribed[2 * int(n) + comp] = float(value)

    def edge_load(self, nodes, traction, scale_total=None):
        """Carga distribuida sobre las aristas de borde con ambos extremos en `nodes`.
        traction = (tx, ty) en Pa. Si scale_total se da, se normaliza para que la
        fuerza total en la direccion dominante sea scale_total."""
        S = set(int(n) for n in np.atleast_1d(nodes))
        f = np.zeros(self.ndof)
        for a, b in self.mesh.boundary_edges():
            if a in S and b in S:
                pa, pb = self.mesh.nodes[a], self.mesh.nodes[b]
                L = np.linalg.norm(pb - pa)
                if self.mode == "axisym":
                    wa = 2 * math.pi * L * (2 * pa[0] + pb[0]) / 6
                    wb = 2 * math.pi * L * (pa[0] + 2 * pb[0]) / 6
                else:
                    wa = wb = self.t * L / 2
                for k in range(2):
                    f[2 * a + k] += traction[k] * wa
                    f[2 * b + k] += traction[k] * wb
        if scale_total is not None:
            k = int(np.argmax(np.abs(traction)))
            tot = f[k::2].sum()
            f *= scale_total / tot
        self.f_ref += f
        return f

    def set_cmod(self, left_node, right_node):
        c = np.zeros(self.ndof)
        c[2 * int(right_node)] = 1.0
        c[2 * int(left_node)] = -1.0
        self.c_cmod = c

    def _Eref(self):
        """Modulo de referencia (escala de la penalizacion y de la deformacion equivalente)."""
        return self.mat.visco.E_inst

    def _dmax(self):
        return float(self.d.max())

    def _no_split(self):
        from .material import FractionalZener
        return isinstance(self.mat.visco, FractionalZener)

    def _commit(self, res):
        self.mat.visco.commit(self.vstate, res["eps"], res["s"], res["trial"])
        self.kappa, self.d, self.sigma = res["kap"], res["d"], res["sig"]

    # ---------------------------------------------------------------- estado
    def reset(self):
        M = self.B.shape[0]          # puntos de integracion (material points)
        self.u = np.zeros(self.ndof)
        self.lam = 0.0
        self._fscale = 0.0
        self.time = 0.0
        self.step = 0
        self.vstate = self.mat.visco.init_state(M, self.nv)
        self.kappa = np.zeros(M)
        self.d = np.zeros(M)
        self.sigma = np.zeros((M, self.nv))
        self.history = []
        self.residual_log = []    # (paso, iteracion, residuo relativo, tangente secante)
        dmg = self.mat.damage
        if dmg is not None:
            self.eps0 = np.full(M, dmg.ft / self.mat.visco.E_inst)
            self.epsf = dmg.eps_f(self.eps0, self.h)
            self.kappa[:] = self.eps0
            bad = self.epsf <= self.eps0
            if np.any(bad):
                lch = self.mat.visco.E_inst * dmg.Gf / dmg.ft ** 2
                warnings.warn(f"{bad.sum()} elementos con snap-back local: reduce h por debajo de "
                              f"2*l_ch = {2 * lch:.3e} m")

    def strains(self, u):
        return np.einsum("mij,mj->mi", self.B, u[self.edofs])

    # ---------------------------------------------------------------- material
    def _material(self, eps, dt, secant=False, tangent=True):
        s, Ealg, trial = self.mat.visco.update(eps, self.vstate, dt, self.step)
        sig_t = s @ self.Dhat.T
        Calg = Ealg * self.Dhat
        M = eps.shape[0]
        dmg = self.mat.damage
        if dmg is None:
            C = np.broadcast_to(Calg, (M, self.nv, self.nv))
            return sig_t, C, trial, self.kappa, np.zeros(M), s
        Eref = self.mat.visco.E_inst
        s1, ds1 = principal_max(sig_t, self.mode)
        eq = np.maximum(s1, 0.0) / Eref
        kap = np.maximum(self.kappa, eq)
        d, dd = dmg.d_and_slope(kap, self.eps0, self.epsf)
        load = (eq > self.kappa) & (dd > 0)
        sig = (1 - d)[:, None] * sig_t
        C = (1 - d)[:, None, None] * Calg[None]
        if np.any(load) and not secant:
            g = (ds1[load] @ Calg) / Eref                  # d eps_eq / d eps
            C = C.copy()
            C[load] -= dd[load, None, None] * sig_t[load, :, None] * g[:, None, :]
        return sig, C, trial, kap, d, s

    def _internal_force(self, sig):
        fe = np.einsum("mji,mj->mi", self.B, sig) * self.w[:, None]
        fint = np.zeros(self.ndof)
        np.add.at(fint, self.edofs.ravel(), fe.ravel())
        return fint

    def _assemble(self, sig, C):
        fe = np.einsum("mji,mj->mi", self.B, sig) * self.w[:, None]
        fint = np.zeros(self.ndof)
        np.add.at(fint, self.edofs.ravel(), fe.ravel())
        ke = np.einsum("mki,mkl,mlj->mij", self.B, C, self.B) * self.w[:, None, None]
        K = sp.csr_matrix((ke.ravel(), (self._rows, self._cols)), shape=(self.ndof, self.ndof))
        return fint, K

    # ---------------------------------------------------------------- solver
    def _newton(self, target, dt, control, tol, maxit, secant=False):
        u, lam = self.u.copy(), self.lam
        pres = np.array(sorted(self.prescribed), dtype=np.int64)
        pval = np.array([self.prescribed[k] for k in pres])
        if control == "disp" and len(pres):
            u[pres] = pval * target
        cons = np.unique(np.concatenate([self.fixed, pres]))
        u[self.fixed] = 0.0
        free = np.setdiff1d(np.arange(self.ndof), cons)
        for it in range(1, maxit + 1):
            eps = self.strains(u)
            sig, C, trial, kap, d, s = self._material(eps, dt, secant)
            fint, K = self._assemble(sig, C)
            if self.P is not None:
                fint = fint + self.P @ u
                K = K + self.P
            R = fint - lam * self.f_ref
            Rf = R[free]
            scale = max(np.linalg.norm(fint), abs(lam) * np.linalg.norm(self.f_ref), 1e-30,
                        1e-2 * getattr(self, "_fscale", 0.0))   # piso: fuerzas que caen a cero
            cres = 0.0
            if control == "cmod":
                cres = (self.c_cmod @ u - target) / max(abs(target), 1e-30)
            elif control == "arc":                 # restriccion g(u) = Delta tau (disipacion)
                gval, agrad = self._arc_constraint(u)
                cres = (gval - target) / max(abs(target), 1e-30)
            rel = np.linalg.norm(Rf) / scale
            if it > 1:
                self.residual_log.append((self.step + 1, it - 1, float(rel), bool(secant)))
            ctol = 1e-10 if control == "cmod" else 1e-6
            if it > 1 and rel <= tol and abs(cres) < ctol:
                return dict(u=u, lam=lam, eps=eps, sig=sig, trial=trial, kap=kap, d=d, s=s,
                            iters=it - 1, scale=scale)
            Kff = K[free][:, free].tocsc()
            try:
                lu = spla.splu(Kff)
            except RuntimeError:
                return None
            du1 = lu.solve(-Rf)
            if control == "cmod":
                du2 = lu.solve(self.f_ref[free])
                cf = self.c_cmod[free]
                dlam = (target - self.c_cmod @ u - cf @ du1) / (cf @ du2)
                du = du1 + dlam * du2
            elif control == "arc":                 # sistema con borde: a.du + 0*dlam = tau - g
                du2 = lu.solve(self.f_ref[free])
                af = agrad[free]
                den = af @ du2
                if not np.isfinite(den) or abs(den) < 1e-300:
                    return None
                dlam = (target - gval - af @ du1) / den
                du = du1 + dlam * du2
            else:
                du = du1
                dlam = 0.0
            if not np.all(np.isfinite(du)):
                return None
            # busqueda lineal por retroceso sobre la norma del residuo
            r0 = np.linalg.norm(Rf)
            alpha = 1.0
            rt = r0
            for _ in range(self.line_search):
                ut = u.copy()
                ut[free] += alpha * du
                lt = lam + alpha * (dlam if control in ("cmod", "arc") else 0.0)
                sg, *_ = self._material(self.strains(ut), dt, secant, tangent=False)
                fi = self._internal_force(sg)
                if self.P is not None:
                    fi = fi + self.P @ ut
                rt = np.linalg.norm((fi - lt * self.f_ref)[free])
                if np.isfinite(rt) and (rt < r0 or it == 1 or not getattr(self, "ls_monotone", True)):
                    break
                alpha *= 0.5
            else:
                if not np.isfinite(rt):          # ningun paso da un estado valido
                    return None
            u[free] += alpha * du
            if control in ("cmod", "arc"):
                lam += alpha * dlam
        return None

    def run(self, targets, dts=None, control="cmod", tol=1e-6, maxit=25, max_split=8,
            callback=None):
        """Recorre la lista de valores objetivo (CMOD o factor de desplazamiento)."""
        targets = np.asarray(targets, dtype=float)
        if dts is None:
            dts = np.ones_like(targets)
        dts = np.broadcast_to(np.asarray(dts, dtype=float), targets.shape)
        prev = self.c_cmod @ self.u if control == "cmod" else (self.history[-1].target
                                                               if self.history else 0.0)
        for T, dt in zip(targets, dts):
            self._advance(prev, T, dt, control, tol, maxit, max_split)
            prev = T
            if callback is not None:
                callback(self)
        return self.history

    def _advance(self, T0, T1, dt, control, tol, maxit, splits_left):
        res = self._newton(T1, dt, control, tol, maxit)
        if res is None:   # respaldo: tangente secante, mas lenta pero robusta
            res = self._newton(T1, dt, control, tol, getattr(self, 'secant_factor', 6) * maxit, secant=True)
            if res is not None:
                self.n_secant = getattr(self, "n_secant", 0) + 1
        if res is None:
            if splits_left == 0 or self._no_split():
                raise RuntimeError(f"Newton no convergio en el paso hacia {T1:.4e}")
            Tm = 0.5 * (T0 + T1)
            self._advance(T0, Tm, dt / 2, control, tol, maxit, splits_left - 1)
            self._advance(Tm, T1, dt / 2, control, tol, maxit, splits_left - 1)
            return
        self._accept(res, dt, T1)

    def _accept(self, res, dt, T1):
        self.u, self.lam = res["u"], res["lam"]
        self._fscale = max(getattr(self, "_fscale", 0.0), float(res.get("scale", 0.0)))
        self._commit(res)
        self.time += dt
        self.step += 1
        cm = float(self.c_cmod @ self.u) if self.c_cmod is not None else float("nan")
        self.history.append(StepResult(self.time, T1, self.lam, cm, self._dmax(),
                                       float(self.von_mises().max()), res["iters"]))

    # ---------------------------------------------------------------- longitud de arco
    def dissipation(self, u=None):
        """Energia disipada acumulada [J] (la define cada modelo con dano)."""
        raise NotImplementedError

    def _arc_constraint(self, u):
        """g(u) = disipacion(u) - disipacion al inicio del paso, y su gradiente."""
        raise NotImplementedError

    def run_arclength(self, ctod_targets, dtau0, dc0=None, dtau_min=None, dtau_max=None,
                      n_opt=5, switch=1e-3, max_steps=400, stop=None, dt=1.0, tol=1e-6,
                      maxit=25, callback=None, verbose=False):
        """Recorre el camino de equilibrio con control mixto apertura/disipacion
        (Gutierrez 2004; Verhoosel, Remmers y Gutierrez 2009).

        1. Arranca con control por apertura (CMOD/CTOD) en los valores ctod_targets mientras
           la grieta no disipa (disipacion < `switch` [J]).
        2. Despues, en cada paso:
           - en una rama donde la carga sube (estable) avanza la apertura en dc; si ese paso no
             converge o disipa mas de 2*dtau (la grieta salto), se descarta y se usa disipacion;
           - en una rama donde la carga baja (ablandamiento o retroceso) pide un incremento de
             disipacion dtau, que sube aunque la carga y las aperturas bajen.
           dtau y dc se adaptan con las iteraciones (factor sqrt(n_opt/iters)); si Newton no
           converge se dividen a la mitad.
        Termina tras max_steps pasos o cuando stop(model) es True. En self.ctrl_log queda el
        control usado en cada paso ("open" o "diss")."""
        dtau_min = dtau0 * 1e-2 if dtau_min is None else dtau_min
        dtau_max = dtau0 * 10 if dtau_max is None else dtau_max
        prev = self.c_cmod @ self.u
        self.ctrl_log = []
        for T in ctod_targets:
            if self.dissipation() > switch:
                break
            self._advance(prev, T, dt, "cmod", tol, maxit, 8)
            prev = T
            self.ctrl_log.append("open")
            if callback is not None:
                callback(self)
        if dc0 is None:
            dc0 = np.diff(np.concatenate([[0.0], np.asarray(ctod_targets, float)])).max()
        dc, dtau, dc_min = dc0, dtau0, dc0 * 1e-4
        mode = "diss"
        n_stuck = 0
        sf = getattr(self, "secant_factor", 6)
        for _ in range(max_steps):
            if stop is not None and stop(self):
                break
            D0, lam0 = self.dissipation(), self.lam
            if mode == "open":
                T = float(self.c_cmod @ self.u) + dc
                res = self._newton(T, dt, "cmod", tol, maxit)
                jump = False
                if res is not None and self.dissipation(res["u"]) - D0 > 2 * dtau0:
                    res, jump = None, True       # la grieta salto: repetir con disipacion
                if verbose:
                    print(f"  open dc={dc:.3e}", "ok" if res is not None else
                          ("salto -> diss" if jump else "fallo"), flush=True)
                if res is None:
                    if jump or dc < 1e-2 * dc0:
                        mode, dtau = "diss", dtau0
                    else:
                        dc *= 0.5
                    continue
                self._accept(res, dt, T)
                self.ctrl_log.append("open")
                n_stuck = 0
                dc = float(np.clip(dc * np.sqrt(n_opt / max(res["iters"], 1)), dc_min, 10 * dc0))
            else:
                res = self._newton(dtau, dt, "arc", tol, maxit)
                if res is None:
                    res = self._newton(dtau, dt, "arc", tol, sf * maxit, secant=True)
                if verbose:
                    print(f"  diss dtau={dtau:.3e}", "ok it=%d lam %.3e->%.3e" % (res["iters"], lam0, res["lam"]) if res is not None else "fallo", flush=True)
                if res is None:
                    dtau *= 0.5
                    if dtau < dtau_min:
                        mode, dtau = "open", dtau0
                        n_stuck += 1
                        if n_stuck >= 3:
                            raise RuntimeError("longitud de arco: ni la apertura ni la disipacion "
                                               "convergen desde este estado")
                    continue
                self._accept(res, dt, D0 + dtau)
                self.ctrl_log.append("diss")
                n_stuck = 0
                dtau = float(np.clip(dtau * np.sqrt(n_opt / max(res["iters"], 1)),
                                     dtau_min, dtau_max))
                if self.lam > lam0:          # la carga vuelve a subir: rama estable
                    mode = "open"
            if callback is not None:
                callback(self)
        return self.history

    # ---------------------------------------------------------------- post
    def von_mises(self, sig=None):
        s = self.sigma if sig is None else sig
        if self.mode == "plane_stress":
            sx, sy, t = s[:, 0], s[:, 1], s[:, 2]
            return np.sqrt(np.maximum(sx ** 2 - sx * sy + sy ** 2 + 3 * t ** 2, 0))
        sx, sy, sz, t = s[:, 0], s[:, 1], s[:, 2], s[:, 3]
        return np.sqrt(0.5 * ((sx - sy) ** 2 + (sy - sz) ** 2 + (sz - sx) ** 2) + 3 * t ** 2)

    def reactions(self):
        f = self._internal_force(self.sigma) - self.lam * self.f_ref
        if self.P is not None:
            f = f + self.P @ self.u
        return f
