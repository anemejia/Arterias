"""Elementos finitos en deformacion finita (formulacion Lagrangiana total).

Reutiliza de `fem.Model` las condiciones de borde, el control por CMOD, el Newton con
busqueda lineal y la particion del paso. Cambia la cinematica y el material:

  - Variable de "deformacion" por punto de integracion: el gradiente de deformacion
    g = [F11, F12, F21, F22] (+ F33 = 1 + u_r/R en axisimetria), con g = g0 + G u.
    G no depende de u (configuracion de referencia), asi que el ensamblaje es el mismo
    que en pequenas deformaciones con B -> G, sigma -> P (primer Piola-Kirchhoff) y
    C -> A = dP/dF (tangente material + geometrica).
  - Esfuerzo plano: F33 se obtiene en cada punto de integracion imponiendo S33 = 0.
  - Dano (crack band en deformacion finita): la variable de historia es la energia
    elastica efectiva kappa = max Psi (solo mientras el mayor esfuerzo principal efectivo es
    positivo), como en los modelos de dano de tejido de Simo/Calvo/Pena. La ley d(kappa) se
    construye con la curva de traccion uniaxial del propio material a lo largo del eje x:
    el dano empieza cuando el esfuerzo de Cauchy llega a f_t (estiramiento lambda0, energia
    W0, esfuerzo nominal P0 = f_t/lambda0) y despues el esfuerzo nominal sigue
        P(lambda) = P0 exp(-(lambda - lambda0)/c)        (exponencial)
        P(lambda) = P0 (1 - (lambda - lambda0)/(2c))     (lineal)
    con c = (G_f/h - W0)/P0, de modo que el area total bajo la curva es G_f/h. En traccion
    uniaxial esto es exacto para cualquier ley hiperelastica; en estados multiaxiales es la
    aproximacion isotropa en energia del modelo.
  - A se calcula por diferencias centrales del modelo constitutivo completo (incluye el
    dano y la condensacion de esfuerzo plano), lo que da la tangente consistente.
"""
import math
import warnings
import numpy as np

from .fem import Model
from .hyper import fiber_directions


class FiniteModel(Model):
    """Problema 2D (plane_stress, plane_strain) o axisimetrico en deformacion finita.

    material: hyper.FiniteMaterial. fiber_reference: eje ("x" o "y") desde el que se mide
    el angulo de fibras en los modos planos. E_ref: modulo que normaliza la deformacion
    equivalente del dano (por defecto el modulo de pequenas deformaciones de la matriz)."""

    def __init__(self, mesh, material, mode="plane_stress", thickness=1.0,
                 band_width="side", fiber_reference="x", E_ref=None, fd_step=1e-6, fbar=None):
        assert mode in ("plane_stress", "plane_strain", "axisym")
        self.mesh, self.mat, self.mode = mesh, material, mode
        self.t = float(thickness)
        self.ng = 5 if mode == "axisym" else 4
        self.nv = self.ng
        self.ndof = 2 * mesh.n_nodes
        import copy
        material = copy.copy(material)
        material.hgo = copy.copy(material.hgo)
        self.mat = material
        if hasattr(material.hgo, "set_fibers"):          # varias capas (LayeredHGO)
            material.hgo = copy.deepcopy(material.hgo)
            material.hgo.set_fibers(mode, fiber_reference)
        else:
            material.hgo.fibers = fiber_directions(material.hgo.beta, mode, fiber_reference)
        self.E0 = float(E_ref) if E_ref is not None else material.hgo.E_small
        self.fiber_reference = fiber_reference
        self.fd = float(fd_step)
        # F-bar (de Souza Neto et al. 1996): evita el bloqueo volumetrico del Q1 con material
        # casi incompresible en deformacion plana y axisimetria
        self.fbar = (mode != "plane_stress" and mesh.nen == 4) if fbar is None else bool(fbar)
        self._build_G()
        if hasattr(material.hgo, "set_fibers"):
            material.hgo.idx = np.asarray(mesh.layer)[self.elem_of_qp]
        self.pres = None
        A = mesh.areas()
        if np.any(A <= 0):
            raise ValueError("Elementos con area no positiva")
        if band_width == "side":
            h = np.sqrt(2 * A) if mesh.nen == 3 else np.sqrt(A)
        elif band_width == "circle":
            h = np.sqrt(4 * A / math.pi)
        else:
            h = np.full_like(A, band_width)
        self.h = h[self.elem_of_qp]
        self.fixed = np.zeros(0, dtype=np.int64)
        self.prescribed = {}
        self.f_ref = np.zeros(self.ndof)
        self.c_cmod = None
        self.P = None
        self.coh = None
        self._secant = False
        self._u = np.zeros(self.ndof)
        self.line_search = 4
        self.secant_factor = 2
        self.reset()

    # ---------------------------------------------------------------- geometria
    def _build_G(self):
        cells = self.mesh.tris
        nen = cells.shape[1]
        p = self.mesh.nodes[cells]
        x, y = p[:, :, 0], p[:, :, 1]
        M = len(cells)
        axi = self.mode == "axisym"
        if nen == 3:
            A2 = (x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0])
            dNx = np.stack([y[:, 1] - y[:, 2], y[:, 2] - y[:, 0], y[:, 0] - y[:, 1]], 1) / A2[:, None]
            dNy = np.stack([x[:, 2] - x[:, 1], x[:, 0] - x[:, 2], x[:, 1] - x[:, 0]], 1) / A2[:, None]
            area = 0.5 * A2
            if axi:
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
                J11, J12 = x @ dxi, y @ dxi
                J21, J22 = x @ deta, y @ deta
                det = J11 * J22 - J12 * J21
                if np.any(det <= 0):
                    raise ValueError("Cuadrilatero con jacobiano no positivo")
                dNx = (J22[:, None] * dxi[None] - J12[:, None] * deta[None]) / det[:, None]
                dNy = (-J21[:, None] * dxi[None] + J11[:, None] * deta[None]) / det[:, None]
                qps.append((N, dNx, dNy, det))
        Gs, ws = [], []
        for N, dNx, dNy, wa in qps:
            G = np.zeros((M, self.ng, 2 * nen))
            G[:, 0, 0::2] = dNx      # F11 = 1 + dux/dX
            G[:, 1, 0::2] = dNy      # F12 = dux/dY
            G[:, 2, 1::2] = dNx      # F21 = duy/dX
            G[:, 3, 1::2] = dNy      # F22 = 1 + duy/dY
            if axi:
                rq = x @ N
                G[:, 4, 0::2] = N[None, :] / rq[:, None]     # F33 = 1 + u_r/R
                ws.append(2 * math.pi * rq * wa)
            else:
                ws.append(self.t * wa)
            Gs.append(G)
        self.nq = len(qps)
        if nen == 4:       # gradiente en el centro del elemento (para F-bar)
            N = np.full(4, 0.25)
            dxi, deta = 0.25 * np.array([-1.0, 1, 1, -1]), 0.25 * np.array([-1.0, -1, 1, 1])
            J11, J12, J21, J22 = x @ dxi, y @ dxi, x @ deta, y @ deta
            det = J11 * J22 - J12 * J21
            dNx = (J22[:, None] * dxi[None] - J12[:, None] * deta[None]) / det[:, None]
            dNy = (-J21[:, None] * dxi[None] + J11[:, None] * deta[None]) / det[:, None]
            Gc = np.zeros((M, self.ng, 2 * nen))
            Gc[:, 0, 0::2], Gc[:, 1, 0::2], Gc[:, 2, 1::2], Gc[:, 3, 1::2] = dNx, dNy, dNx, dNy
            if axi:
                Gc[:, 4, 0::2] = N[None, :] / (x @ N)[:, None]
            self.Bc = np.repeat(Gc, self.nq, axis=0)
        self.B = np.stack(Gs, 1).reshape(-1, self.ng, 2 * nen)
        self.w = np.stack(ws, 1).reshape(-1)
        edofs = np.stack([2 * cells + k for k in range(2)], 2).reshape(M, -1)
        self.edofs = np.repeat(edofs, self.nq, axis=0)
        self.elem_of_qp = np.repeat(np.arange(M), self.nq)
        nd = 2 * nen
        self._rows = np.repeat(self.edofs, nd, axis=1).ravel()
        self._cols = np.tile(self.edofs, (1, nd)).ravel()
        self.g0 = np.array([1.0, 0.0, 0.0, 1.0, 1.0][:self.ng])

    # ---------------------------------------------------------------- estado
    def _Eref(self):
        return self.E0

    def _no_split(self):
        return False

    def reset(self):
        n = self.B.shape[0]
        self.u = np.zeros(self.ndof)
        self.lam = 0.0
        self._fscale = 0.0
        self.time = 0.0
        self.step = 0
        self.history = []
        self.residual_log = []
        self.Q = np.zeros((n, 3, 3))
        self.Siso_n = np.zeros((n, 3, 3))
        self.lam3 = np.ones(n)
        self.kappa = np.zeros(n)
        self.d = np.zeros(n)
        self.sigma = np.zeros((n, 3, 3))          # Cauchy
        self.Pv = np.zeros((n, self.ng))
        self.g = np.tile(self.g0, (n, 1))
        if getattr(self, "coh", None) is not None:
            self.coh_kappa = self.coh["d0"].copy()
            self.coh_D = np.zeros(len(self.coh_kappa))
        dmg = self.mat.damage
        if dmg is not None:
            if not hasattr(self, "_tab"):
                self._tab = uniaxial_table(self.mat.hgo, dmg, self.mode, self.fiber_reference,
                                           h_min=float(self.h.min()))
            tb = self._tab
            self.W0, self.lam0, self.P0 = tb["W0"], tb["lam0"], tb["P0"]
            self.c_soft = (dmg.Gf / self.h - self.W0) / self.P0
            self.kappa[:] = self.W0
            if np.any(self.c_soft <= 0):
                hmax = dmg.Gf / self.W0
                warnings.warn(f"{(self.c_soft <= 0).sum()} puntos con snap-back local: "
                              f"h debe ser menor que G_f/W0 = {hmax:.3e} m")
                self.c_soft = np.maximum(self.c_soft, 1e-12)

    def _d_of_kappa(self, kap):
        tb, dmg = self._tab, self.mat.damage
        d = np.zeros_like(kap)
        on = kap > self.W0
        if not np.any(on):
            return d
        lam = np.interp(kap[on], tb["W"], tb["lam"], right=np.nan)
        x = (lam - self.lam0) / self.c_soft[on]
        if dmg.law == "linear":
            Pt = self.P0 * np.maximum(1 - x / 2, 0.0)
        else:
            Pt = self.P0 * np.exp(-x)
        Pu = np.interp(lam, tb["lam"], tb["P"])
        dv = 1 - Pt / Pu
        dv = np.where(np.isfinite(dv), dv, dmg.d_max)
        d[on] = np.clip(dv, 0.0, dmg.d_max)
        return d

    def strains(self, u):
        self._u = u
        if self.fbar:
            self._gc = self.g0 + np.einsum("mij,mj->mi", self.Bc, u[self.edofs])
        return self.g0 + np.einsum("mij,mj->mi", self.B, u[self.edofs])

    # ---------------------------------------------------------------- zona cohesiva
    def add_cohesive(self, pairs, trib, ft, Gf, law="exponential", K0=None,
                     normal=(1.0, 0.0), delta0_ratio=0.01):
        """Interfaz cohesiva entre pares de nodos duplicados (mesh.split_line).

        Ley traccion-separacion intrinseca con dano escalar D(kappa), kappa = max historico de
        la apertura efectiva delta = sqrt(<dn>^2 + dt^2). Tramo elastico con rigidez K0 hasta
        delta0 = ft/K0 y luego ablandamiento exponencial o lineal con area total Gf por unidad
        de area de grieta (exacto). En compresion normal no hay dano (contacto con K0).
        Integracion nodal (Lobatto) con el area tributaria de cada par en la configuracion
        de referencia. Por defecto delta0 = delta0_ratio * Gf/ft."""
        from .material import Damage
        pairs = np.asarray(pairs)
        dmg = Damage(ft, Gf, law, d_max=1.0)     # separacion completa: traccion cero
        if law == "smooth":
            # T = K0 d exp(-d/dp): pico ft en d = dp, area e ft dp = Gf
            dp = Gf / (math.e * ft)
            K0, d0, df = math.e * ft / dp, 0.0, dp
        else:
            if K0 is None:
                K0 = ft / (delta0_ratio * Gf / ft)
            d0 = ft / K0
            df = dmg.eps_f(d0, 1.0)
        n = np.asarray(normal, float) / np.linalg.norm(normal)
        self.coh = dict(L=pairs[:, 0], R=pairs[:, 1], A=np.asarray(trib) * self.t, dmg=dmg,
                        K0=float(K0), d0=np.full(len(pairs), d0),
                        df=np.full(len(pairs), df), eps_c=0.01 * delta0_ratio * Gf / ft,
                        n=n, tv=np.array([-n[1], n[0]]))
        self.coh_kappa = np.full(len(pairs), d0)
        self.coh_D = np.zeros(len(pairs))
        self._build_diss_table()

    def _build_diss_table(self, n=4000):
        """Tabla de la disipacion por unidad de area D_coh(kappa) = W(kappa) - (1-D)K0 kappa^2/2
        (trabajo en carga monotona menos energia elastica recuperable)."""
        c = self.coh
        d0, df, K0 = c["d0"][0], c["df"][0], c["K0"]
        top = df if c["dmg"].law == "linear" else d0 + 60 * (df - d0)
        if c["dmg"].law == "smooth":
            top = 60 * df
        k = np.concatenate([np.linspace(0, d0, 50)[:-1], d0 + (top - d0) *
                            np.linspace(0, 1, n) ** 3])
        D, _ = c["dmg"].d_and_slope(k, np.full_like(k, d0), np.full_like(k, df))
        T = (1 - D) * K0 * k
        W = np.concatenate([[0.0], np.cumsum(0.5 * (T[1:] + T[:-1]) * np.diff(k))])
        self._diss_k = k
        self._diss_v = np.maximum(W - 0.5 * (1 - D) * K0 * k ** 2, 0.0)

    def _diss_density(self, kap):
        c = self.coh
        v = np.interp(kap, self._diss_k, self._diss_v, right=self._diss_v[-1])
        D, dD = c["dmg"].d_and_slope(kap, c["d0"], c["df"])
        return v, 0.5 * c["K0"] * kap ** 2 * dD          # D_coh y su derivada (= Y D')

    def dissipation(self, u=None):
        """Energia disipada por la zona cohesiva [J]; con u=None, la del estado aceptado."""
        if getattr(self, "coh", None) is None:
            raise NotImplementedError("la disipacion solo esta definida para la zona cohesiva")
        kap = self.coh_kappa if u is None else self._coh_state(u)["kap"]
        return float(self.coh["A"] @ self._diss_density(kap)[0])

    def run_crack_front(self, dc0, max_steps=400, kappa_next=3.0, n_opt=5, dc_min=None,
                        dc_max=None, stop=None, dt=1.0, tol=1e-6, maxit=25, callback=None,
                        verbose=False):
        """Control indirecto por la apertura del frente de la grieta (de Borst 1987).

        En cada paso se controla la apertura normal del primer par cohesivo cuya kappa aun no
        llega a kappa_next veces la apertura de referencia (delta en el pico para la ley
        "smooth", delta_f para las otras). Ese punto material siempre se abre mientras la
        grieta avanza, aun cuando la carga y las aperturas lejanas bajan (retroceso), asi que
        es un parametro monotono del camino. El incremento dc se adapta con las iteraciones
        y se divide a la mitad si Newton no converge."""
        c = self.coh
        ref = float(c["df"][0])
        dc_min = dc0 * 1e-4 if dc_min is None else dc_min
        dc_max = dc0 * 10 if dc_max is None else dc_max
        dc = dc0
        nvec = c["n"]
        for _ in range(max_steps):
            if stop is not None and stop(self):
                break
            open_ = np.flatnonzero(self.coh_kappa < kappa_next * ref)
            if len(open_) == 0:
                break
            k = int(open_[0])
            cv = np.zeros(self.ndof)
            for j in range(2):
                cv[2 * c["R"][k] + j] += nvec[j]
                cv[2 * c["L"][k] + j] -= nvec[j]
            self.c_cmod = cv
            T = float(cv @ self.u) + dc
            res = self._newton(T, dt, "cmod", tol, maxit)
            if res is None:
                res = self._newton(T, dt, "cmod", tol, getattr(self, "secant_factor", 6) * maxit,
                                   secant=True)
            if verbose:
                print(f"  frente par {k} dc={dc:.3e}", "ok" if res is not None else "fallo",
                      flush=True)
            if res is None:
                dc *= 0.5
                if dc < dc_min:
                    raise RuntimeError("control por el frente: el paso minimo no converge")
                continue
            self._accept(res, dt, T)
            self.front_log = getattr(self, "front_log", []) + [k]
            if callback is not None:
                callback(self)
            dc = float(np.clip(dc * np.sqrt(n_opt / max(res["iters"], 1)), dc_min, dc_max))
        return self.history

    def _arc_constraint(self, u):
        c = self.coh
        dL = np.stack([u[2 * c["L"]], u[2 * c["L"] + 1]], 1)
        dR = np.stack([u[2 * c["R"]], u[2 * c["R"] + 1]], 1)
        dl = dR - dL
        dn, dt = dl @ c["n"], dl @ c["tv"]
        dnp = np.maximum(dn, 0.0)
        de = np.sqrt(dnp ** 2 + dt ** 2)
        kap, skap = self._coh_kappa_trial(de)
        if c["dmg"].law != "smooth":
            skap = (de >= self.coh_kappa * (1 - 1e-12)).astype(float)
        v, dv = self._diss_density(kap)
        g = float(c["A"] @ v) - self.dissipation()
        vd = dnp[:, None] * c["n"][None] + dt[:, None] * c["tv"][None]
        gdu = (c["A"] * dv * skap / np.where(de > 0, de, 1.0))[:, None] * vd
        a = np.zeros(self.ndof)
        for k in range(2):
            np.add.at(a, 2 * c["R"] + k, gdu[:, k])
            np.add.at(a, 2 * c["L"] + k, -gdu[:, k])
        return g, a

    def _coh_state(self, u, tangent=False, secant=False):
        c = self.coh
        dL = np.stack([u[2 * c["L"]], u[2 * c["L"] + 1]], 1)
        dR = np.stack([u[2 * c["R"]], u[2 * c["R"] + 1]], 1)
        dl = dR - dL
        dn, dt = dl @ c["n"], dl @ c["tv"]
        dnp = np.maximum(dn, 0.0)
        de = np.sqrt(dnp ** 2 + dt ** 2)
        kap, skap = self._coh_kappa_trial(de)
        D, dD = c["dmg"].d_and_slope(kap, c["d0"], c["df"])
        K0 = c["K0"]
        # contacto suavizado: Tn = (1-D) K0 dn + D K0 c(dn), c(dn) = -eps ln(1 + exp(-dn/eps))
        # (~dn en compresion, ~0 en apertura). Evita que un par roto cambie de golpe entre
        # abierto (rigidez 0) y cerrado (rigidez K0), lo que hace oscilar al Newton.
        eps = c["eps_c"]
        z = -dn / eps
        cdn = -eps * np.logaddexp(0.0, z)
        sgm = np.exp(-np.logaddexp(0.0, -z))          # c'(dn) = 1/(1 + exp(dn/eps))
        Tn = (1 - D) * K0 * dn + D * K0 * cdn
        Tt = (1 - D) * K0 * dt
        T = Tn[:, None] * c["n"][None] + Tt[:, None] * c["tv"][None]
        out = dict(T=T, kap=kap, D=D)
        if tangent:
            nn, tt = np.outer(c["n"], c["n"]), np.outer(c["tv"], c["tv"])
            kn = (1 - D) * K0 + D * K0 * sgm
            Kt = kn[:, None, None] * nn + ((1 - D) * K0)[:, None, None] * tt
            load = (skap > 0) & (dD > 0) & (de > 0)
            if np.any(load) and not secant:
                dD = dD * skap                                 # d kappa / d delta
                vd = dnp[:, None] * c["n"][None] + dt[:, None] * c["tv"][None]
                g = vd / np.where(de > 0, de, 1.0)[:, None]                       # d delta / d u
                dTdD = (dn - cdn)[:, None] * c["n"][None] + dt[:, None] * c["tv"][None]  # -dT/dD/K0
                Kt[load] -= (K0 * dD[load])[:, None, None] * dTdD[load][:, :, None] * g[load][:, None, :]
            out["K"] = Kt
        return out

    def _coh_kappa_trial(self, de):
        """kappa de prueba y d kappa/d delta. Ley "smooth": max suavizado
        kappa = kappa_n + w ln(1 + exp((delta - kappa_n)/w)), con w = eps_c, para que el
        residuo sea derivable (el Newton no oscila entre carga y descarga)."""
        kn = self.coh_kappa
        if self.coh["dmg"].law == "smooth":
            w = self.coh["eps_c"]
            z = (de - kn) / w
            return kn + w * np.logaddexp(0.0, z), np.exp(-np.logaddexp(0.0, -z))
        return np.maximum(kn, de), (de >= kn).astype(float)

    def _coh_force(self, u):
        c = self.coh
        st = self._coh_state(u)
        f = np.zeros(self.ndof)
        F = st["T"] * c["A"][:, None]
        for k in range(2):
            np.add.at(f, 2 * c["R"] + k, F[:, k])
            np.add.at(f, 2 * c["L"] + k, -F[:, k])
        return f

    def _internal_force(self, sig):
        f = super()._internal_force(sig)
        if getattr(self, "coh", None) is not None:
            f = f + self._coh_force(self._u)
        if self.pres is not None:
            f = f - self._pressure(self._u)[0]
        return f

    # ---------------------------------------------------------------- presion seguidora
    def add_pressure(self, edges):
        """Presion seguidora (actua sobre la superficie deformada) en los lados `edges`
        (pares de nodos a, b). La normal (t_y, -t_x), con t = x_b - x_a en la configuracion
        actual, debe apuntar hacia el solido: en la cara interna de un tubo (r, z) basta con
        ordenar los lados en z creciente. La magnitud es self.p_cur [Pa]."""
        self.pres = np.asarray(edges, dtype=np.int64)
        self.p_cur = 0.0

    def _pressure(self, u, tangent=False):
        e = self.pres
        X = self.mesh.nodes
        xa = X[e[:, 0]] + np.stack([u[2 * e[:, 0]], u[2 * e[:, 0] + 1]], 1)
        xb = X[e[:, 1]] + np.stack([u[2 * e[:, 1]], u[2 * e[:, 1] + 1]], 1)
        v = np.stack([xb[:, 1] - xa[:, 1], -(xb[:, 0] - xa[:, 0])], 1)
        if self.mode == "axisym":
            c = 2 * math.pi / 6
            wa, wb = c * (2 * xa[:, 0] + xb[:, 0]), c * (xa[:, 0] + 2 * xb[:, 0])
            dwa, dwb = c * np.array([2.0, 0, 1, 0]), c * np.array([1.0, 0, 2, 0])
        else:
            wa = wb = np.full(len(e), self.t / 2)
            dwa = dwb = np.zeros(4)
        p = self.p_cur
        f = np.zeros(self.ndof)
        fa, fb = p * v * wa[:, None], p * v * wb[:, None]
        for k in range(2):
            np.add.at(f, 2 * e[:, 0] + k, fa[:, k])
            np.add.at(f, 2 * e[:, 1] + k, fb[:, k])
        if not tangent:
            return f, None
        dv = np.array([[0.0, -1, 0, 1], [1.0, 0, -1, 0]])          # dv/d[xa, ya, xb, yb]
        ke = np.zeros((len(e), 4, 4))
        ke[:, 0:2, :] = p * (wa[:, None, None] * dv[None] + v[:, :, None] * dwa[None, None, :])
        ke[:, 2:4, :] = p * (wb[:, None, None] * dv[None] + v[:, :, None] * dwb[None, None, :])
        dofs = np.stack([2 * e[:, 0], 2 * e[:, 0] + 1, 2 * e[:, 1], 2 * e[:, 1] + 1], 1)
        return f, (ke, dofs)

    # ---------------------------------------------------------------- material
    def _F(self, g, lam3):
        n = g.shape[0]
        F = np.zeros((n, 3, 3))
        F[:, 0, 0], F[:, 0, 1], F[:, 1, 0], F[:, 1, 1] = g[:, 0], g[:, 1], g[:, 2], g[:, 3]
        F[:, 2, 2] = g[:, 4] if self.mode == "axisym" else lam3
        return F

    def _effective(self, F, dt):
        """S efectivo (sin dano): partes isocorica total (con viscosidad) y volumetrica."""
        hgo, vis = self.mat.hgo, self.mat.visco
        Siso, Svol, J = hgo.stresses(F)
        Qn = None
        Siso_tot = Siso
        if vis is not None:
            beta, tau = vis
            a = math.exp(-dt / tau)
            Qn = a * self.Q + beta * math.sqrt(a) * (Siso - self.Siso_n)
            Siso_tot = Siso + Qn
        return Siso, Siso_tot, Svol, J, Qn

    def _solve_lam3(self, g, dt, l3=None):
        """Esfuerzo plano: F33 tal que S33 efectivo = 0 (Newton escalar por punto)."""
        l3 = (self.lam3 if l3 is None else l3).copy()
        scale = self.mat.hgo.mu + self.mat.hgo.k1 + 1e-30
        for _ in range(30):
            F = self._F(g, l3)
            _, St, Sv, _, _ = self._effective(F, dt)
            f = St[:, 2, 2] + Sv[:, 2, 2]
            if np.max(np.abs(f)) < 1e-11 * scale:
                break
            dl = 1e-7 * l3
            F2 = self._F(g, l3 + dl)
            _, St2, Sv2, _, _ = self._effective(F2, dt)
            df = (St2[:, 2, 2] + Sv2[:, 2, 2] - f) / dl
            step = -f / np.where(np.abs(df) > 0, df, 1.0)
            l3 = np.maximum(l3 + step, 0.2 * l3)
        return l3

    def _eval(self, g, dt, dfix=None, l3_init=None, kref=None, gc=None):
        if self.mode == "plane_stress":
            l3 = self._solve_lam3(g, dt, l3_init)
        else:
            l3 = self.lam3
        F = self._F(g, l3)
        a2 = None
        if self.fbar:       # F_bar = (J_c/J)^(1/3) F ; P_eff = (J_c/J)^(2/3) F S(F_bar)
            gcq = self._gc if gc is None else gc
            Fc = self._F(gcq, l3)
            al = (np.linalg.det(Fc) / np.linalg.det(F)) ** (1.0 / 3.0)
            a2 = al * al
            F_true, F = F, al[:, None, None] * F
        Siso, St, Sv, J, Qn = self._effective(F, dt)
        dmg = self.mat.damage
        n = g.shape[0]
        if dmg is not None:
            s1 = max_principal_cauchy(F, St + Sv, J)
            W = self.mat.hgo.energy(F)
            eq = np.where(s1 > 0, W, 0.0)
            # crack band: una sola variable de dano por elemento (promedio de sus puntos)
            eq = np.repeat(eq.reshape(-1, self.nq).mean(1), self.nq)
            kap = np.maximum(self.kappa if kref is None else kref, eq)
            d = self._d_of_kappa(kap) if dfix is None else dfix
        else:
            kap, d = self.kappa, np.zeros(n)
        # el dano escala todo S efectivo: asi S33 = 0 sigue valiendo en esfuerzo plano y no hay
        # salto de tangente en J = 1 (con K grande ese salto impide converger al Newton)
        S = (1 - d)[:, None, None] * (St + Sv)
        if a2 is not None:     # P = a2 F_true S = F_bar S / al  -> se usa F_true escalado
            S = a2[:, None, None] * S
            F = F_true
        F11, F12, F21, F22, F33 = F[:, 0, 0], F[:, 0, 1], F[:, 1, 0], F[:, 1, 1], F[:, 2, 2]
        S11, S12, S22, S33 = S[:, 0, 0], S[:, 0, 1], S[:, 1, 1], S[:, 2, 2]
        Pv = np.stack([F11 * S11 + F12 * S12, F11 * S12 + F12 * S22,
                       F21 * S11 + F22 * S12, F21 * S12 + F22 * S22, F33 * S33], 1)[:, :self.ng]
        trial = dict(Q=Qn, Siso=Siso, lam3=l3, F=F, S=S, J=J,
                     loading=(kap > self.kappa) if dmg is not None else None)
        if dmg is not None:
            Se = St + Sv
            S11, S12, S22, S33 = Se[:, 0, 0], Se[:, 0, 1], Se[:, 1, 1], Se[:, 2, 2]
            trial["Peff"] = np.stack([F11 * S11 + F12 * S12, F11 * S12 + F12 * S22,
                                      F21 * S11 + F22 * S12, F21 * S12 + F22 * S22,
                                      F33 * S33], 1)[:, :self.ng]
            trial["kap"] = kap
        return Pv, trial, kap, d

    def _material(self, g, dt, secant=False, tangent=True):
        Pv, trial, kap, d = self._eval(g, dt)
        self._dmg_tan = None
        self._secant = secant
        if not tangent:
            return Pv, None, trial, kap, d, None
        n = g.shape[0]
        A = np.zeros((n, self.ng, self.ng))
        h = self.fd
        dfix = d if self.mat.damage is not None else None
        for k in range(self.ng):          # tangente con el dano congelado
            gp, gm = g.copy(), g.copy()
            gp[:, k] += h
            gm[:, k] -= h
            Pp = self._eval(gp, dt, dfix, trial["lam3"])[0]
            Pm = self._eval(gm, dt, dfix, trial["lam3"])[0]
            A[:, :, k] = (Pp - Pm) / (2 * h)
        self._Ac = None
        if self.fbar:              # dependencia de P_q respecto al gradiente del centro
            Ac = np.zeros((n, self.ng, self.ng))
            gc = self._gc
            for k in range(self.ng):
                gp, gm = gc.copy(), gc.copy()
                gp[:, k] += h
                gm[:, k] -= h
                Pp = self._eval(g, dt, dfix, trial["lam3"], gc=gp)[0]
                Pm = self._eval(g, dt, dfix, trial["lam3"], gc=gm)[0]
                Ac[:, :, k] = (Pp - Pm) / (2 * h)
            self._Ac = Ac
        if self.mat.damage is not None and not secant:
            # termino del dano: d_e depende del promedio de la energia del elemento,
            # dPsi/dF = P efectivo  ->  dP_q/dg_p = -d'(kappa) / nq * Peff_q (x) Peff_p
            load = trial["loading"] & (d < self.mat.damage.d_max) & (kap > self.W0)
            if np.any(load):
                dk = 1e-6 * kap[load]
                ids = np.where(load)[0]
                dd = (self._d_of_kappa_pts(kap[load] + dk, ids)
                      - self._d_of_kappa_pts(kap[load] - dk, ids)) / (2 * dk)
                self._dmg_tan = (np.where(load)[0], dd, trial["Peff"][load])
        return Pv, A, trial, kap, d, None

    def _d_of_kappa_pts(self, kap, idx):
        c_save = self.c_soft
        self.c_soft = c_save[idx]
        try:
            return self._d_of_kappa(kap)
        finally:
            self.c_soft = c_save

    def _assemble(self, sig, C):
        fint, K = super()._assemble(sig, C)
        if self.fbar and getattr(self, "_Ac", None) is not None:
            import scipy.sparse as sp
            ke = np.einsum("mki,mkl,mlj->mij", self.B, self._Ac, self.Bc) * self.w[:, None, None]
            K = K + sp.csr_matrix((ke.ravel(), (self._rows, self._cols)), shape=K.shape)
        if getattr(self, "coh", None) is not None:
            import scipy.sparse as sp
            c = self.coh
            st = self._coh_state(self._u, tangent=True, secant=self._secant)
            fint = fint + self._coh_force(self._u)
            Ka = st["K"] * c["A"][:, None, None]
            dofs = np.concatenate([np.stack([2 * c["L"], 2 * c["L"] + 1], 1),
                                   np.stack([2 * c["R"], 2 * c["R"] + 1], 1)], 1)   # (np,4)
            Bc = np.array([[-1, 0, 1, 0], [0, -1, 0, 1]], float)
            ke = np.einsum("ai,nab,bj->nij", Bc, Ka, Bc)
            r = np.repeat(dofs, 4, axis=1).ravel()
            cc = np.tile(dofs, (1, 4)).ravel()
            K = K + sp.csr_matrix((ke.ravel(), (r, cc)), shape=K.shape)
        if self.pres is not None:
            import scipy.sparse as sp
            fp, (ke, dofs) = self._pressure(self._u, tangent=True)
            fint = fint - fp
            r = np.repeat(dofs, 4, axis=1).ravel()
            cc = np.tile(dofs, (1, 4)).ravel()
            K = K - sp.csr_matrix((ke.ravel(), (r, cc)), shape=K.shape)
        if self._dmg_tan is None:
            return fint, K
        import scipy.sparse as sp
        idx, dd, Pe = self._dmg_tan
        # vectores por punto: v_q = w_q G_q^T Peff_q  y  u_q = G_q^T Peff_q
        Gq = self.B[idx]
        v = np.einsum("qij,qi->qj", Gq, Pe) * self.w[idx, None]
        u = np.einsum("qij,qi->qj", Gq, Pe)
        el = self.elem_of_qp[idx]
        rows, cols, vals = [], [], []
        nd = Gq.shape[2]
        for e in np.unique(el):
            sel = np.where(el == e)[0]
            ve, ue = v[sel].sum(0), u[sel].sum(0)
            coef = -dd[sel].mean() / self.nq
            dofs = self.edofs[idx[sel[0]]]
            rows.append(np.repeat(dofs, nd))
            cols.append(np.tile(dofs, nd))
            vals.append((coef * np.outer(ve, ue)).ravel())
        Kx = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                           shape=K.shape)
        return fint, K + Kx

    def _commit(self, res):
        tr = res["trial"]
        if tr["Q"] is not None:
            self.Q = tr["Q"]
        self.Siso_n = tr["Siso"]
        self.lam3 = tr["lam3"]
        self.kappa, self.d = res["kap"], res["d"]
        F, S, J = tr["F"], tr["S"], tr["J"]
        self.sigma = np.einsum("nik,nkl,njl->nij", F, S, F) / J[:, None, None]
        self.Pv = res["sig"]
        self.g = res["eps"]
        self.F = F
        if getattr(self, "coh", None) is not None:
            st = self._coh_state(res["u"])
            self.coh_kappa, self.coh_D = st["kap"], st["D"]

    def _dmax(self):
        dm = float(self.d.max()) if len(self.d) else 0.0
        if getattr(self, "coh", None) is not None:
            dm = max(dm, float(self.coh_D.max()))
        return dm

    # ---------------------------------------------------------------- post
    def von_mises(self, sig=None):
        s = self.sigma if sig is None else sig
        dev = s - np.trace(s, axis1=1, axis2=2)[:, None, None] / 3 * np.eye(3)
        return np.sqrt(1.5 * np.einsum("nij,nij->n", dev, dev))

    def reactions(self):
        self._u = self.u
        f = self._internal_force(self.Pv) - self.lam * self.f_ref
        if self.P is not None:
            f = f + self.P @ self.u
        return f


def max_principal_cauchy(F, S, J):
    """Mayor esfuerzo principal de sigma = F S F^T / J para F y S con estructura 2D."""
    F11, F12, F21, F22, F33 = F[:, 0, 0], F[:, 0, 1], F[:, 1, 0], F[:, 1, 1], F[:, 2, 2]
    S11, S12, S22, S33 = S[:, 0, 0], S[:, 0, 1], S[:, 1, 1], S[:, 2, 2]
    T11, T12 = F11 * S11 + F12 * S12, F11 * S12 + F12 * S22
    T21, T22 = F21 * S11 + F22 * S12, F21 * S12 + F22 * S22
    s11 = (T11 * F11 + T12 * F12) / J
    s12 = (T11 * F21 + T12 * F22) / J
    s22 = (T21 * F21 + T22 * F22) / J
    s33 = F33 * S33 * F33 / J
    c, r = 0.5 * (s11 + s22), np.sqrt((0.5 * (s11 - s22)) ** 2 + s12 ** 2)
    return np.maximum(c + r, s33)


def uniaxial_table(hgo, dmg, mode, fiber_reference="x", h_min=None, n=800):
    """Curva de traccion uniaxial a lo largo de x del material sin dano.

    Devuelve lambda0 (Cauchy = f_t), W0 = Psi(lambda0), P0 = f_t/lambda0 y una tabla
    (lambda, Psi, P nominal) hasta donde la rama de ablandamiento ya no la necesita.
    La axisimetria se calibra en esfuerzo plano con la misma orientacion de fibras."""
    from .mesh import rectangle_mesh
    from .hyper import FiniteMaterial
    m_mode = "plane_stress" if mode == "axisym" else mode
    saved = hgo.fibers
    mesh = rectangle_mesh(0.0, 1.0, 0.0, 1.0, 1, 1, element="quad")
    m = FiniteModel(mesh, FiniteMaterial(hgo), mode=m_mode, fiber_reference=fiber_reference)
    x, y = mesh.nodes[:, 0], mesh.nodes[:, 1]
    m.fix(np.where(x == 0)[0], (0,))
    m.fix(np.where(y == 0)[0], (1,))
    m.prescribe(np.where(x == 1)[0], 0, 1.0)
    ft = dmg.ft

    def state(u):
        m.reset()
        m.run([u], control="disp")
        return m.sigma[:, 0, 0].mean(), float(m.mat.hgo.energy(m.F).mean()), m.Pv[:, 0].mean()

    lo, hi = 0.0, 0.02
    while state(hi)[0] < ft:
        lo, hi = hi, hi * 1.5
        if hi > 50:
            raise RuntimeError("el material no llega a f_t en traccion uniaxial")
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if state(mid)[0] < ft:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-9 * hi:
            break
    u0 = 0.5 * (lo + hi)
    _, W0, _ = state(u0)
    if hgo.k1 > 0 and len(hgo.fibers):
        # las fibras dejan de rigidizarse al llegar a la resistencia (se rompen): sin esto la
        # rama de ablandamiento exigiria d -> 1 frente a un esfuerzo efectivo exponencial
        hgo.E_cap = max(float(m.mat.hgo.fiber_E(m.F).max()), 1e-12)
        m.mat.hgo.E_cap = hgo.E_cap
    lam0 = 1 + u0
    P0 = ft / lam0
    c_max = (dmg.Gf / h_min - W0) / P0 if h_min else 1.0
    span = (2.0 if dmg.law == "linear" else 15.0) * max(c_max, 1e-6)
    lams, Ws, Ps = [1.0], [0.0], [0.0]
    m.reset()
    for lam in np.linspace(1, lam0 + span, n)[1:]:
        try:
            m.run([lam - 1], control="disp")
        except RuntimeError:
            break
        W, P = float(m.mat.hgo.energy(m.F).mean()), m.Pv[:, 0].mean()
        if not (np.isfinite(W) and np.isfinite(P)):
            break
        lams.append(lam); Ws.append(W); Ps.append(P)
        if P > 1e6 * P0:
            break
    hgo.fibers = saved
    return dict(lam=np.array(lams), W=np.array(Ws), P=np.array(Ps), lam0=lam0, W0=W0, P0=P0)
