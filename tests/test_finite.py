"""Verificacion del nucleo de deformacion finita (nivel 1, paso 3)."""
import math
import warnings
import numpy as np
from arteriafem import rectangle_mesh, Damage
from arteriafem.hyper import HGO, FiniteMaterial, fiber_directions
from arteriafem.finite import FiniteModel

warnings.simplefilter("ignore")
MU = 10e3


def _uniaxial(mode, hgo, lam, axis=0, steps=5, nx=2, **kw):
    x0 = 1.0 if mode == "axisym" else 0.0
    mesh = rectangle_mesh(x0, x0 + 1, 0, 1, nx, nx, element="quad")
    m = FiniteModel(mesh, FiniteMaterial(hgo, **kw), mode=mode)
    x, y = mesh.nodes[:, 0], mesh.nodes[:, 1]
    if axis == 0:
        m.fix(np.where(x == x.min())[0], (0,))
        m.fix(np.where(y == 0)[0], (1,))
        m.prescribe(np.where(x == x.max())[0], 0, 1.0)
    else:
        m.fix(np.where(y == 0)[0], (1,))
        m.prescribe(np.where(y == 1)[0], 1, 1.0)
    m.run(np.linspace(0, lam - 1, steps + 1)[1:], control="disp")
    return m


def test_neo_hooke_uniaxial_esfuerzo_plano():
    lam = 2.0
    m = _uniaxial("plane_stress", HGO(MU, K=1e5 * MU), lam)
    exact = MU * (lam ** 2 - 1 / lam)
    assert abs(m.sigma[:, 0, 0].mean() / exact - 1) < 1e-3


def test_neo_hooke_deformacion_plana_y_axisimetria():
    lam = 1.5
    m = _uniaxial("plane_strain", HGO(MU, K=1e5 * MU), lam)
    assert abs(m.sigma[:, 0, 0].mean() / (MU * (lam ** 2 - lam ** -2)) - 1) < 1e-3
    m = _uniaxial("axisym", HGO(MU, K=1e5 * MU), lam, axis=1)
    assert abs(m.sigma[:, 1, 1].mean() / (MU * (lam ** 2 - 1 / lam)) - 1) < 1e-3


def test_hgo_uniaxial_en_la_direccion_de_las_fibras():
    k1, k2, lam = 50e3, 2.0, 1.4
    m = _uniaxial("plane_stress", HGO(MU, k1, k2, beta=0.0, K=1e6 * MU), lam)
    I4 = lam ** 2
    exact = MU * (lam ** 2 - 1 / lam) + 4 * k1 * (I4 - 1) * math.exp(k2 * (I4 - 1) ** 2) * I4
    assert abs(m.sigma[:, 0, 0].mean() / exact - 1) < 2e-3


def test_esfuerzos_por_componentes_igual_a_forma_general():
    h = HGO(MU, 50e3, 3.0, beta=35, kappa=0.1)
    rng = np.random.default_rng(1)
    F = np.zeros((6, 3, 3))
    F[:, :2, :2] = np.eye(2) + 0.3 * rng.standard_normal((6, 2, 2))
    F[:, 2, 2] = 1 + 0.2 * rng.random(6)
    F[:, :2, :2] *= np.sign(np.linalg.det(F[:, :2, :2]))[:, None, None]
    for mode in ("plane_stress", "axisym"):
        h.fibers = fiber_directions(35, mode)
        a, b = h.stresses(F), h.stresses_general(F)
        for i in range(2):
            assert np.abs(a[i] - b[i]).max() < 1e-10 * np.abs(b[i]).max()


def test_objetividad_rotacion_rigida():
    mesh = rectangle_mesh(0, 1, 0, 1, 2, 2, element="quad")
    m = FiniteModel(mesh, FiniteMaterial(HGO(MU, 50e3, 2.0, beta=30, K=1e5 * MU)),
                    mode="plane_strain")
    th = math.radians(60)
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    U = np.diag([1.2, 1 / 1.2])
    X = mesh.nodes

    def solve(T):
        m.reset()
        xs = X @ T.T
        for n in range(len(X)):
            for k in range(2):
                m.prescribed[2 * n + k] = xs[n, k] - X[n, k]
        m.run([1.0], control="disp")
        return m.sigma.mean(0)

    s1, s2 = solve(U), solve(R @ U)
    R3 = np.eye(3)
    R3[:2, :2] = R
    assert np.abs(R3 @ s1 @ R3.T - s2).max() < 1e-8 * np.abs(s1).max()


def test_relajacion_viscoelastica_finita():
    beta, tau, mu = 0.57, 68.0, 0.2e6
    mesh = rectangle_mesh(0, 1, 0, 1, 1, 1, element="quad")
    m = FiniteModel(mesh, FiniteMaterial(HGO(mu), visco=(beta, tau)), mode="plane_stress")
    x, y = mesh.nodes[:, 0], mesh.nodes[:, 1]
    m.fix(np.where(x == 0)[0], (0,))
    m.fix(np.where(y == 0)[0], (1,))
    m.prescribe(np.where(x == 1)[0], 0, 1.0)
    m.run([1e-3], dts=[1e-6], control="disp")
    s_inf = 3 * mu * 1e-3
    assert abs(m.sigma[:, 0, 0].mean() / s_inf - (1 + beta)) < 2e-3
    for _ in range(34):
        m.run([1e-3], dts=[2.0], control="disp")
    assert abs(m.sigma[:, 0, 0].mean() / s_inf - (1 + beta * math.exp(-1))) < 2e-3


def _energia_disipada(hgo, law, a, stretch_max):
    Gf, ft = 50.0, 1e6
    mesh = rectangle_mesh(0, a, 0, a, 1, 1, element="quad")
    m = FiniteModel(mesh, FiniteMaterial(hgo, damage=Damage(ft, Gf, law)),
                    mode="plane_stress", thickness=1e-3)
    x, y = mesh.nodes[:, 0], mesh.nodes[:, 1]
    m.fix(np.where(x == 0)[0], (0,))
    m.fix(np.where(y == 0)[0], (1,))
    R = np.where(x == a)[0]
    m.prescribe(R, 0, 1.0)
    F, U = [0.0], [0.0]
    for u in np.linspace(0, a * (stretch_max - 1), 2500)[1:]:
        m.run([u], control="disp")
        F.append(m.reactions()[2 * R].sum())
        U.append(u)
    return np.trapezoid(F, U) / (Gf * a * 1e-3)


def test_energia_de_fractura_neo_hooke():
    assert abs(_energia_disipada(HGO(0.5e6), "linear", 5e-5, 13) - 1) < 0.01
    assert abs(_energia_disipada(HGO(0.5e6), "exponential", 5e-5, 13) - 1) < 0.02


def test_energia_de_fractura_hgo():
    hgo = HGO(0.05e6, 0.5e6, 5.0, beta=40.0)
    assert abs(_energia_disipada(hgo, "linear", 2e-5, 9) - 1) < 0.02


def _cohesiva(law, umax):
    from arteriafem.mesh import split_line
    a = 1e-4
    mesh = rectangle_mesh(0, 2 * a, 0, a, 2, 2, element="quad")
    mesh, pairs, trib = split_line(mesh, a, 0.0)
    m = FiniteModel(mesh, FiniteMaterial(HGO(0.05e6, 0.5e6, 5.0, beta=30)),
                    mode="plane_stress", thickness=1e-3)
    m.add_cohesive(pairs, trib, ft=0.5e6, Gf=20.0, law=law)
    x, y = mesh.nodes[:, 0], mesh.nodes[:, 1]
    m.fix(np.where(x == 0)[0], (0,))
    m.fix(np.where((y == 0) & ((x == 0) | np.isclose(x, 2 * a)))[0], (1,))
    R = np.where(np.isclose(x, 2 * a))[0]
    m.prescribe(R, 0, 1.0)
    F, U = [0.0], [0.0]
    for u in np.linspace(0, umax, 600)[1:]:
        m.run([u], control="disp")
        F.append(m.reactions()[2 * R].sum())
        U.append(u)
    return np.trapezoid(F, U) / (20.0 * a * 1e-3), max(F) / (a * 1e-3)


def test_zona_cohesiva_energia_y_resistencia():
    for law, umax in (("exponential", 1.2e-3), ("linear", 1.2e-4), ("smooth", 1.2e-3)):
        W, peak = _cohesiva(law, umax)
        assert abs(W - 1) < 0.005
        assert abs(peak / 0.5e6 - 1) < 0.01


def test_tabla_disipacion_cohesiva():
    """La disipacion acumulada de la ley cohesiva tiende a Gf (todas las leyes)."""
    from arteriafem.problems import tissue_notched_beam
    for law in ("exponential", "linear", "smooth"):
        m = tissue_notched_beam("coronaria", "media", law=law, elems_per_height=7)
        assert abs(m._diss_v[-1] / m.params["Gf"] - 1) < 2e-3


def test_tubo_grueso_inflado():
    """Seccion axisimetrica de tres capas (HGO, F-bar, presion seguidora) contra el tubo
    grueso incompresible semianalitico."""
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "examples"))
    from seccion_arteria import p_tubo_grueso
    from arteriafem.problems import artery_section, inflate
    m = artery_section("aorta", n_rad=(3, 4, 3))
    inflate(m, [8e3, 16e3], stretch_steps=10)
    ri = m.params["r_i"] + m.u[2 * m.mesh.groups["inner"][0]]
    assert abs(p_tubo_grueso(m, ri) / 16e3 - 1) < 5e-3
