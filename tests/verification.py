"""Pruebas de verificacion de nivel 1 (soluciones exactas).

Cada funcion devuelve un diccionario con el error medido y si pasa el criterio.
Se usan desde pytest (test_verification.py) y desde examples/verificar.py.
"""
import math
import numpy as np

from arteriafem import (Model, Material, Elastic, Zener, FractionalZener, Damage,
                        rectangle_mesh)


def _uniaxial_model(visco, damage=None, L=1.0, H=1.0, nx=2, ny=2, mode="plane_stress",
                    element="tri"):
    mesh = rectangle_mesh(0, L, 0, H, nx, ny, element=element)
    m = Model(mesh, Material(visco, nu=0.3, damage=damage), mode=mode, thickness=1.0)
    x, y = mesh.nodes[:, 0], mesh.nodes[:, 1]
    left = np.flatnonzero(np.isclose(x, 0))
    right = np.flatnonzero(np.isclose(x, L))
    corner = np.flatnonzero(np.isclose(x, 0) & np.isclose(y, 0))
    m.fix(left, comps=(0,))
    m.fix(corner, comps=(1,))
    m.prescribe(right, 0, 1.0)
    return m, right


def patch_test(element="tri"):
    E, L, delta = 2.0e6, 1.0, 1e-3
    m, right = _uniaxial_model(Elastic(E), nx=5, ny=4, element=element)
    m.run([delta], control="disp")
    sx = m.sigma[:, 0]
    err = np.max(np.abs(sx - E * delta / L)) / (E * delta / L)
    err_y = np.max(np.abs(m.sigma[:, 1])) / (E * delta / L)
    e = max(err, err_y)
    return dict(name=f"Patch test (traccion uniforme), {element}", error=e, criterio="< 1e-10", ok=e < 1e-10)


def lame_cylinder(levels=(8, 16, 32, 64), element="tri"):
    """Cilindro de pared gruesa a presion interna, axisimetrico, deformacion plana en z."""
    E, nu, ri, ro, p = 1.0e6, 0.3, 1.0, 2.0, 1.0e4
    errs = []
    for n in levels:
        mesh = rectangle_mesh(ri, ro, 0.0, 0.1, n, max(1, n // 8), element=element)
        m = Model(mesh, Material(Elastic(E), nu), mode="axisym")
        r, z = mesh.nodes[:, 0], mesh.nodes[:, 1]
        m.fix(np.flatnonzero(np.isclose(z, 0) | np.isclose(z, 0.1)), comps=(1,))
        m.edge_load(np.flatnonzero(np.isclose(r, ri)), (p, 0.0))
        m.lam = 1.0
        m.run([1.0], control="disp")
        A = p * ri ** 2 / (ro ** 2 - ri ** 2)
        ur_ex = (1 + nu) / E * A * ((1 - 2 * nu) * r + ro ** 2 / r)
        e = np.sqrt(np.mean((m.u[0::2] - ur_ex) ** 2)) / np.max(np.abs(ur_ex))
        errs.append(e)
    rate = math.log(errs[-2] / errs[-1]) / math.log(2)
    return dict(name=f"Cilindro de Lame (axisimetrico), {element}", error=errs[-1], orden=rate,
                criterio="error RMS nodal de orden 2 (P1)", ok=rate > 1.9)


def zener_relaxation():
    Einf, E1, tau, eps0 = 0.68e6, 0.39e6, 68.0, 1e-3
    dt0 = 1e-6
    ts = np.concatenate([[dt0], np.linspace(1.0, 300.0, 300)])
    m2, _ = _uniaxial_model(Zener(Einf, E1, tau), nx=1, ny=1)
    sig = []
    m2.run([eps0], dts=[dt0], control="disp")
    for t_prev, t in zip(ts[:-1], ts[1:]):
        m2.run([eps0], dts=[t - t_prev], control="disp")
        sig.append(m2.sigma[0, 0])
    sig = np.array(sig)
    ex = eps0 * (Einf + E1 * np.exp(-ts[1:] / tau))
    e = np.max(np.abs(sig - ex) / ex)
    return dict(name="Relajacion Zener (salto de deformacion)", error=e, criterio="< 0.5 %",
                ok=e < 5e-3)


def mittag_leffler(alpha, z, terms=200):
    k = np.arange(terms)
    out = []
    for zz in np.atleast_1d(z):
        s, term = 0.0, None
        for kk in range(terms):
            lg = math.lgamma(alpha * kk + 1)
            val = (-1) ** kk * math.exp(kk * math.log(abs(zz)) - lg) if zz != 0 else (1.0 if kk == 0 else 0.0)
            s += val
            if kk > 5 and abs(val) < 1e-16:
                break
        out.append(s)
    return np.array(out)


def fractional_relaxation(dt=0.25, T=300.0):
    fz = FractionalZener.from_palomares()
    eps0 = 1e-3
    m, _ = _uniaxial_model(fz, nx=1, ny=1)
    n = int(round(T / dt))
    sig = []
    for k in range(n):
        m.run([eps0], dts=[dt], control="disp")
        sig.append(m.sigma[0, 0])
    t = dt * np.arange(1, n + 1)
    ex = eps0 * (fz.Einf + fz.E1 * mittag_leffler(fz.alpha, -(t / fz.tau) ** fz.alpha))
    mask = t >= 10.0
    e = np.max(np.abs(np.array(sig)[mask] - ex[mask]) / ex[mask])
    return dict(name="Relajacion Zener fraccional (Mittag-Leffler)", error=e,
                criterio="< 1 % para t >= 10 s", ok=e < 1e-2, t=t, sig=np.array(sig), ex=ex)


def softening_energy(law="exponential", element="tri"):
    """Barra en traccion uniforme que se dana por completo: energia disipada = Gf * area."""
    E, ft, Gf, a = 2.0e6, 0.5e6, 50.0, 2e-4
    dmg = Damage(ft=ft, Gf=Gf, law=law)
    mesh = rectangle_mesh(0, a, 0, a, 1, 1, element=element)
    m = Model(mesh, Material(Elastic(E), nu=0.0, damage=dmg), mode="plane_stress", thickness=1.0)
    x, y = mesh.nodes[:, 0], mesh.nodes[:, 1]
    left = np.flatnonzero(np.isclose(x, 0)); right = np.flatnonzero(np.isclose(x, a))
    m.fix(left, comps=(0,)); m.fix(np.flatnonzero(np.isclose(x, 0) & np.isclose(y, 0)), comps=(1,))
    m.prescribe(right, 0, 1.0)
    epsf = m.epsf.max()
    umax = a * (epsf * (25 if law == "exponential" else 1.2))
    us = np.concatenate([np.linspace(0, 2 * a * ft / E, 50)[1:], np.geomspace(2 * a * ft / E, umax, 3000)[1:]])
    F = []
    for u in us:
        m.run([u], control="disp")
        F.append(-m.reactions()[2 * left].sum())
    F = np.concatenate([[0.0], F]); U = np.concatenate([[0.0], us])
    W = np.trapezoid(F, U)
    expected = Gf * a * 1.0
    e = abs(W - expected) / expected
    return dict(name=f"Energia disipada, ablandamiento {law}, {element}", error=e, criterio="< 1 %", ok=e < 1e-2)


ALL = [patch_test, lame_cylinder, zener_relaxation, fractional_relaxation,
       lambda: softening_energy("exponential"), lambda: softening_energy("linear"),
       lambda: patch_test("quad"), lambda: lame_cylinder(element="quad"),
       lambda: softening_energy("exponential", "quad"), lambda: softening_energy("linear", "quad")]
