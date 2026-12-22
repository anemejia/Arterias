"""Modelos constitutivos: elasticidad, Zener, Zener fraccional y dano crack band.

Notacion de Voigt:
  plane_stress : [exx, eyy, 2exy]                      (3 componentes)
  plane_strain : [exx, eyy, ezz=0, 2exy]               (4 componentes)
  axisym       : [err, ezz, ett, 2erz]                 (4 componentes)

La viscoelasticidad se aplica al tensor elastico completo con coeficiente de Poisson
constante: sigma_tilde = D_hat(nu) . s, donde s es un vector "modulo x deformacion" que
sigue la ley escalar del modelo (Zener o fraccional). D_hat es el tensor con E = 1.
"""
from dataclasses import dataclass
import math
import numpy as np


def unit_elastic_matrix(mode, nu):
    if mode == "plane_stress":
        c = 1.0 / (1.0 - nu ** 2)
        return c * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]], dtype=float)
    lam = nu / ((1 + nu) * (1 - 2 * nu))
    mu = 1.0 / (2 * (1 + nu))
    return np.array([[lam + 2 * mu, lam, lam, 0],
                     [lam, lam + 2 * mu, lam, 0],
                     [lam, lam, lam + 2 * mu, 0],
                     [0, 0, 0, mu]], dtype=float)


# ---------------------------------------------------------------- viscoelasticidad
class Elastic:
    """s = E * eps."""
    def __init__(self, E):
        self.E = float(E)
        self.E_inst = self.E

    def init_state(self, n, nv):
        return {}

    def update(self, eps, state, dt, step):
        return self.E * eps, self.E, {}

    def commit(self, state, eps, s, trial):
        pass


class Zener:
    """Solido lineal estandar: s = Einf*eps + q,  dq/dt + q/tau = E1 deps/dt.
    Integracion exacta para deformacion lineal dentro del paso (incondicionalmente estable)."""
    def __init__(self, Einf, E1, tau):
        self.Einf, self.E1, self.tau = float(Einf), float(E1), float(tau)
        self.E_inst = self.Einf + self.E1

    def init_state(self, n, nv):
        return {"q": np.zeros((n, nv)), "eps": np.zeros((n, nv))}

    def update(self, eps, state, dt, step):
        x = dt / self.tau
        a = math.exp(-x)
        g = (1 - a) / x if x > 1e-12 else 1.0
        q = a * state["q"] + self.E1 * g * (eps - state["eps"])
        return self.Einf * eps + q, self.Einf + self.E1 * g, {"q": q}

    def commit(self, state, eps, s, trial):
        state["q"] = trial["q"]
        state["eps"] = eps.copy()


class FractionalZener:
    """Zener fraccional (Caputo), forma del documento:
        s + tau^a D^a s = Einf*eps + (Einf+E1) tau^a D^a eps
    discretizado con Grunwald-Letnikov (paso dt constante). memory=None guarda toda la historia."""
    def __init__(self, Einf, E1, tau, alpha, memory=None):
        self.Einf, self.E1, self.tau, self.alpha = map(float, (Einf, E1, tau, alpha))
        self.E_inst = self.Einf + self.E1
        self.memory = memory
        self._w = np.array([1.0])
        self._dt = None

    @classmethod
    def from_palomares(cls, E1=0.68e6, E2=0.39e6, eta=2.14e6, alpha=0.4028, **kw):
        """Constantes de Palomares-Ruiz et al. 2015 (ref. [35]) en su notacion."""
        tau = (eta / E2) ** (1.0 / alpha)
        return cls(Einf=E1, E1=E2, tau=tau, alpha=alpha, **kw)

    def weights(self, n):
        if len(self._w) < n + 1:
            w = np.empty(n + 1)
            w[0] = 1.0
            for j in range(1, n + 1):
                w[j] = w[j - 1] * (1 - (self.alpha + 1) / j)
            self._w = w
        return self._w[: n + 1]

    def init_state(self, n, nv):
        return {"eps_hist": [], "s_hist": []}

    def update(self, eps, state, dt, step):
        if self._dt is None:
            self._dt = dt
        elif abs(dt - self._dt) > 1e-9 * self._dt:
            raise ValueError("Grunwald-Letnikov requiere paso de tiempo constante")
        c = (self.tau / dt) ** self.alpha
        Ei = self.Einf + self.E1
        eh, sh = state["eps_hist"], state["s_hist"]
        n = len(eh)
        L = n if self.memory is None else min(n, self.memory)
        w = self.weights(L)
        hist = 0.0
        for j in range(1, L + 1):
            hist = hist + w[j] * (Ei * eh[n - j] - sh[n - j])
        Ealg = (self.Einf + Ei * c) / (1 + c)
        s = (self.Einf + Ei * c) / (1 + c) * eps + c / (1 + c) * hist
        return s, Ealg, {}

    def commit(self, state, eps, s, trial):
        state["eps_hist"].append(eps.copy())
        state["s_hist"].append(s.copy())


# ---------------------------------------------------------------- dano
@dataclass
class Damage:
    """Dano escalar isotropico, criterio de Rankine, regularizacion crack band.
    law: 'exponential' (COMSOL por defecto) o 'linear' (bilineal, Figura 6 del articulo)."""
    ft: float                 # resistencia a traccion [Pa]
    Gf: float                 # energia de fractura [J/m^2]
    law: str = "exponential"
    d_max: float = 0.99999

    def eps_f(self, eps0, h):
        if self.law == "linear":
            return 2 * self.Gf / (self.ft * h)
        # exponencial: area total bajo la curva = Gf/h = ft*eps0/2 + ft*(epsf-eps0)
        return self.Gf / (self.ft * h) + eps0 / 2

    def d_and_slope(self, kappa, eps0, epsf):
        d = np.zeros_like(kappa)
        dd = np.zeros_like(kappa)
        if self.law == "smooth":
            # ley suave (tipo Xu-Needleman): T = K0 d exp(-d/dp), D = 1 - exp(-kappa/dp),
            # con dp = epsf. Sin quiebre en el pico: el dano empieza desde cero.
            dv = 1 - np.exp(-kappa / epsf)
            sl = (1 - dv) / epsf
            capped = dv >= self.d_max
            dv = np.minimum(dv, self.d_max)
            sl[capped] = 0.0
            return dv, sl
        on = kappa > eps0
        k = kappa[on]
        if self.law == "linear":
            ef = epsf[on]
            dv = np.where(k < ef, ef * (k - eps0[on]) / (k * (ef - eps0[on])), 1.0)
            sl = np.where(k < ef, ef * eps0[on] / (k ** 2 * (ef - eps0[on])), 0.0)
        else:
            e0, ef = eps0[on], epsf[on]
            ex = np.exp(-(k - e0) / (ef - e0))
            dv = 1 - (e0 / k) * ex
            sl = (1 - dv) * (1 / k + 1 / (ef - e0))
        capped = dv >= self.d_max
        dv = np.minimum(dv, self.d_max)
        sl[capped] = 0.0
        d[on], dd[on] = dv, sl
        return d, dd


def principal_max(sig, mode):
    """Mayor esfuerzo principal y su derivada respecto al vector de Voigt."""
    if mode == "plane_stress":
        sx, sy, txy = sig[:, 0], sig[:, 1], sig[:, 2]
    else:
        sx, sy, sz, txy = sig[:, 0], sig[:, 1], sig[:, 2], sig[:, 3]
    c = 0.5 * (sx + sy)
    a = 0.5 * (sx - sy)
    R = np.sqrt(a ** 2 + txy ** 2) + 1e-300
    s1 = c + R
    nv = sig.shape[1]
    dv = np.zeros_like(sig)
    ix = 0
    dv[:, 0] = 0.5 + 0.5 * a / R
    dv[:, 1] = 0.5 - 0.5 * a / R
    dv[:, nv - 1] = txy / R
    if mode != "plane_stress":
        out = sz > s1
        s1 = np.where(out, sz, s1)
        dv[out] = 0.0
        dv[out, 2] = 1.0
    return s1, dv


class Material:
    """Material de una capa: modelo viscoelastico (o elastico) + dano opcional."""
    def __init__(self, visco, nu, damage=None, name=""):
        self.visco = visco
        self.nu = float(nu)
        self.damage = damage
        self.name = name
