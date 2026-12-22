"""Hiperelasticidad anisotropa (Holzapfel-Gasser-Ogden) en deformacion finita.

Energia por unidad de volumen de referencia (forma casi incompresible):

    Psi = U(J) + mu/2 (I1b - 3) + sum_i k1/(2 k2) [exp(k2 Ei^2) - 1]
    Ei  = kappa (I1b - 3) + (1 - 3 kappa)(I4b_i - 1)      (solo si Ei > 0: fibras en traccion)
    U(J) = K/4 (J^2 - 1 - 2 ln J)

con Cb = J^(-2/3) C, I1b = tr Cb, I4b_i = a_i . Cb . a_i. Todas las funciones trabajan con
arreglos (n, 3, 3). Indices 0, 1 = plano del modelo (x, y) o (r, z); 2 = fuera del plano
(espesor en esfuerzo/deformacion plana, direccion circunferencial theta en axisimetria).

Viscoelasticidad finita (Simo 1987; Holzapfel, Nonlinear Solid Mechanics, sec. 6.10): una
variable interna Q por rama de Maxwell actua sobre el esfuerzo isocorico,
    Q_{n+1} = a Q_n + beta sqrt(a) (S_iso,n+1 - S_iso,n),   a = exp(-dt/tau)
y S_iso total = S_iso + Q. beta es la razon de modulos E1/Einf del Zener.
"""
import math
import numpy as np


def fiber_directions(beta_deg, mode, reference="x"):
    """Dos familias de fibras simetricas a +/- beta.

    Planos (esfuerzo/deformacion plana): fibras en el plano x-y, beta medido desde el eje
    `reference` ("x" o "y"). Axisimetria: fibras en el plano theta-z, beta medido desde la
    direccion circunferencial (convencion de Holzapfel)."""
    b = math.radians(beta_deg)
    if mode == "axisym":
        return [np.array([0.0, math.sin(b), math.cos(b)]),
                np.array([0.0, -math.sin(b), math.cos(b)])]
    if reference == "x":
        return [np.array([math.cos(b), math.sin(b), 0.0]),
                np.array([math.cos(b), -math.sin(b), 0.0])]
    return [np.array([math.sin(b), math.cos(b), 0.0]),
            np.array([-math.sin(b), math.cos(b), 0.0])]


class HGO:
    """Material de Holzapfel-Gasser-Ogden con dispersion kappa (Gasser et al. 2006).

    mu, k1 y K en Pa; k2 y kappa adimensionales. Con k1 = 0 es neo-Hooke casi incompresible.
    K por defecto = 200 mu (nu ~ 0,4975)."""
    def __init__(self, mu, k1=0.0, k2=1.0, beta=0.0, kappa=0.0, K=None, name=""):
        self.mu, self.k1, self.k2 = float(mu), float(k1), float(k2)
        self.beta, self.kappa = float(beta), float(kappa)
        self.K = float(K) if K is not None else 1e4 * (self.mu + self.k1)
        self.name = name
        self.fibers = []          # lo fija el modelo segun el modo (fiber_directions)
        self.E_cap = np.inf       # tope de la rigidizacion exponencial (lo fija el dano)

    @property
    def E_small(self):
        """Modulo de Young del limite de pequenas deformaciones de la parte isotropa."""
        return 9 * self.K * self.mu / (3 * self.K + self.mu)

    def _dpsi(self, E):
        """d Psi_fibra / d E. Despues de E_cap sigue la recta tangente (continuidad C2):
        la rigidizacion exponencial se detiene cuando la fibra llega a su resistencia."""
        Ec = np.minimum(E, self.E_cap)
        ex = np.exp(np.minimum(self.k2 * Ec ** 2, 600.0))
        d1 = self.k1 * Ec * ex
        if np.isfinite(self.E_cap):
            d2 = self.k1 * ex * (1 + 2 * self.k2 * Ec ** 2)
            d1 = d1 + d2 * (E - Ec)
        return d1

    def _psi_f(self, E):
        Ec = np.minimum(E, self.E_cap)
        ex = np.exp(np.minimum(self.k2 * Ec ** 2, 600.0))
        W = self.k1 / (2 * self.k2) * (ex - 1)
        if np.isfinite(self.E_cap):
            x = E - Ec
            W = W + self.k1 * Ec * ex * x + 0.5 * self.k1 * ex * (1 + 2 * self.k2 * Ec ** 2) * x ** 2
        return W

    def fiber_E(self, F):
        """E_i de cada familia de fibras, (n, nfam)."""
        C = np.einsum("nki,nkj->nij", F, F)
        J = np.linalg.det(F)
        Cb = (J ** (-2.0 / 3.0))[:, None, None] * C
        I1b = np.trace(Cb, axis1=1, axis2=2)
        out = [self.kappa * (I1b - 3) + (1 - 3 * self.kappa) * (np.einsum("i,nij,j->n", a, Cb, a) - 1)
               for a in self.fibers]
        return np.stack(out, 1) if out else np.zeros((len(F), 0))

    def energy(self, F):
        """Energia de deformacion Psi por unidad de volumen de referencia, (n,) (modos 2D)."""
        F11, F12, F21, F22, F33 = F[:, 0, 0], F[:, 0, 1], F[:, 1, 0], F[:, 1, 1], F[:, 2, 2]
        C11 = F11 * F11 + F21 * F21
        C12 = F11 * F12 + F21 * F22
        C22 = F12 * F12 + F22 * F22
        C33 = F33 * F33
        J = (F11 * F22 - F12 * F21) * F33
        J = np.where(J > 0, J, np.nan)
        J23 = J ** (-2.0 / 3.0)
        I1b = J23 * (C11 + C22 + C33)
        W = 0.25 * self.K * (J ** 2 - 1 - 2 * np.log(J)) + 0.5 * self.mu * (I1b - 3)
        if self.k1 > 0:
            for a in self.fibers:
                a0, a1, a2 = a
                I4b = J23 * (a0 * a0 * C11 + 2 * a0 * a1 * C12 + a1 * a1 * C22 + a2 * a2 * C33)
                Ei = np.maximum(self.kappa * (I1b - 3) + (1 - 3 * self.kappa) * (I4b - 1), 0.0)
                W = W + self._psi_f(Ei)
        return W

    def stresses(self, F):
        """Segundo tensor de Piola-Kirchhoff, partes isocorica y volumetrica, (n,3,3).

        Usa la estructura de los modos 2D (F13 = F23 = F31 = F32 = 0): C tiene un bloque
        2x2 en el plano y C33 aparte, y todo se escribe por componentes."""
        F11, F12, F21, F22, F33 = F[:, 0, 0], F[:, 0, 1], F[:, 1, 0], F[:, 1, 1], F[:, 2, 2]
        C11 = F11 * F11 + F21 * F21
        C12 = F11 * F12 + F21 * F22
        C22 = F12 * F12 + F22 * F22
        C33 = F33 * F33
        det2 = F11 * F22 - F12 * F21
        J = det2 * F33
        J = np.where(J > 0, J, np.nan)
        dC = C11 * C22 - C12 * C12
        Ci11, Ci12, Ci22, Ci33 = C22 / dC, -C12 / dC, C11 / dC, 1.0 / C33
        J23 = J ** (-2.0 / 3.0)
        I1b = J23 * (C11 + C22 + C33)
        # S_bar = 2 dPsi/dCb (componentes 11, 12, 22, 33)
        S11 = np.full_like(J, self.mu)
        S22 = S11.copy()
        S33 = S11.copy()
        S12 = np.zeros_like(J)
        if self.k1 > 0:
            for a in self.fibers:
                a0, a1, a2 = a
                I4b = J23 * (a0 * a0 * C11 + 2 * a0 * a1 * C12 + a1 * a1 * C22 + a2 * a2 * C33)
                Ei = np.maximum(self.kappa * (I1b - 3) + (1 - 3 * self.kappa) * (I4b - 1), 0.0)
                d1 = 2 * self._dpsi(Ei)
                k, w = self.kappa, 1 - 3 * self.kappa
                S11 = S11 + d1 * (k + w * a0 * a0)
                S22 = S22 + d1 * (k + w * a1 * a1)
                S33 = S33 + d1 * (k + w * a2 * a2)
                S12 = S12 + d1 * (w * a0 * a1)
        SC = S11 * C11 + 2 * S12 * C12 + S22 * C22 + S33 * C33
        t = SC / 3
        n = len(J)
        Siso = np.zeros((n, 3, 3))
        Siso[:, 0, 0] = J23 * (S11 - t * Ci11)
        Siso[:, 0, 1] = Siso[:, 1, 0] = J23 * (S12 - t * Ci12)
        Siso[:, 1, 1] = J23 * (S22 - t * Ci22)
        Siso[:, 2, 2] = J23 * (S33 - t * Ci33)
        Jp = 0.5 * self.K * (J * J - 1.0)
        Svol = np.zeros((n, 3, 3))
        Svol[:, 0, 0] = Jp * Ci11
        Svol[:, 0, 1] = Svol[:, 1, 0] = Jp * Ci12
        Svol[:, 1, 1] = Jp * Ci22
        Svol[:, 2, 2] = Jp * Ci33
        return Siso, Svol, J

    def stresses_general(self, F):
        """Version general (3D, cualquier F) para verificar la de componentes."""
        C = np.einsum("nki,nkj->nij", F, F)
        J = np.linalg.det(F)
        Ci = np.linalg.inv(C)
        J23 = J ** (-2.0 / 3.0)
        Cb = J23[:, None, None] * C
        I1b = np.trace(Cb, axis1=1, axis2=2)
        eye = np.eye(3)
        Sb = self.mu * np.broadcast_to(eye, C.shape).copy()
        if self.k1 > 0:
            for a in self.fibers:
                A = np.outer(a, a)
                I4b = np.einsum("i,nij,j->n", a, Cb, a)
                Ei = np.maximum(self.kappa * (I1b - 3) + (1 - 3 * self.kappa) * (I4b - 1), 0.0)
                d1 = self._dpsi(Ei)
                Sb += 2 * d1[:, None, None] * (self.kappa * eye + (1 - 3 * self.kappa) * A)
        SC = np.einsum("nij,nij->n", Sb, C)
        Siso = J23[:, None, None] * (Sb - (SC / 3)[:, None, None] * Ci)
        p = 0.5 * self.K * (J - 1.0 / J)
        Svol = (J * p)[:, None, None] * Ci
        return Siso, Svol, J


class FiniteMaterial:
    """Capa de tejido en deformacion finita: HGO + viscoelasticidad opcional + dano crack band.

    visco = (beta, tau): razon E1/Einf y tiempo de relajacion [s] (Zener finito).
    damage = material.Damage(ft, Gf, law): umbral en el mayor esfuerzo principal de Cauchy
    efectivo (Rankine) y ablandamiento regularizado con el ancho de banda del elemento."""
    def __init__(self, hgo, damage=None, visco=None, name=""):
        self.hgo, self.damage, self.visco = hgo, damage, visco
        self.name = name or hgo.name


class LayeredHGO:
    """Varios materiales HGO en una misma malla (capas de la pared, placa).

    layers: lista de HGO; el modelo asigna a cada punto de integracion el indice de su capa
    (self.idx) a partir de mesh.layer (indice por elemento). Expone la misma interfaz que HGO
    para el modelo (stresses, energy, mu, k1, K)."""
    def __init__(self, layers, name="capas"):
        import copy
        self.layers = [copy.copy(h) for h in layers]
        self.name = name
        self.idx = None
        self.beta = 0.0
        self.E_cap = np.inf

    @property
    def mu(self):
        return max(h.mu for h in self.layers)

    @property
    def k1(self):
        return max(h.k1 for h in self.layers)

    @property
    def K(self):
        return max(h.K for h in self.layers)

    @property
    def E_small(self):
        return max(h.E_small for h in self.layers)

    def set_fibers(self, mode, reference):
        for h in self.layers:
            h.fibers = fiber_directions(h.beta, mode, reference) if h.k1 > 0 else []

    def _check(self, F):
        if self.idx is None or len(self.idx) != len(F):
            raise ValueError("LayeredHGO: el indice de capa no corresponde a los puntos")

    def energy(self, F):
        self._check(F)
        W = np.zeros(len(F))
        for k, h in enumerate(self.layers):
            s = self.idx == k
            if np.any(s):
                W[s] = h.energy(F[s])
        return W

    def stresses(self, F):
        self._check(F)
        n = len(F)
        Siso, Svol, J = np.zeros((n, 3, 3)), np.zeros((n, 3, 3)), np.zeros(n)
        for k, h in enumerate(self.layers):
            s = self.idx == k
            if np.any(s):
                Siso[s], Svol[s], J[s] = h.stresses(F[s])
        return Siso, Svol, J
