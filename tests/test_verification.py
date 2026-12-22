import pytest
from verification import ALL


@pytest.mark.parametrize("fn", ALL)
def test_level1(fn):
    r = fn()
    assert r["ok"], r


def test_conector_rigido():
    """Conector rigido en la base de un bloque: ux igual en todos los nodos y uy lineal en x."""
    import numpy as np
    from arteriafem import rectangle_mesh, Material, Elastic, Model
    mesh = rectangle_mesh(0.0, 1.0, 0.0, 1.0, 6, 6, element="quad")
    m = Model(mesh, Material(Elastic(1.0), 0.3), mode="plane_stress")
    x, y = mesh.nodes[:, 0], mesh.nodes[:, 1]
    base, top = np.where(y < 1e-12)[0], np.where(y > 1 - 1e-12)[0]
    m.rigid_connector(base, fix_x=True, fix_y=True)
    f = np.zeros(m.ndof)
    f[2 * top + 1] = x[top] - 0.5          # momento: tira de un lado y empuja del otro
    f[2 * top] = 0.1
    m.f_ref = f
    import scipy.sparse.linalg as spla
    eps0 = np.zeros((m.B.shape[0], m.nv))
    _, C, *_ = m._material(eps0, 1.0)
    _, K = m._assemble(np.zeros_like(eps0), C)
    u = spla.spsolve((K + m.P).tocsc(), f)
    ux, uy = u[2 * base], u[2 * base + 1]
    assert np.ptp(ux) < 1e-3 * np.abs(u).max()
    a = np.polyfit(x[base], uy, 1)
    assert np.abs(np.polyval(a, x[base]) - uy).max() < 1e-3 * np.abs(u).max()
    assert abs(np.polyval(a, 0.5)) < 1e-3 * np.abs(u).max()   # centro fijo
    assert abs(a[0]) > 1e-3 * np.abs(u).max()                   # pero gira
