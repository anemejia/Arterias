"""Mallas de triangulos lineales."""
from dataclasses import dataclass, field
import numpy as np


@dataclass
class Mesh:
    nodes: np.ndarray          # (N, 2) coordenadas (x, y) o (r, z)
    tris: np.ndarray           # (M, 3) triangulos o (M, 4) cuadrilateros, antihorario
    groups: dict = field(default_factory=dict)  # nombre -> indices de nodos

    @property
    def n_nodes(self):
        return self.nodes.shape[0]

    @property
    def n_elems(self):
        return self.tris.shape[0]

    @property
    def nen(self):
        """Nodos por elemento: 3 (triangulo P1) o 4 (cuadrilatero Q1)."""
        return self.tris.shape[1]

    def areas(self):
        p = self.nodes[self.tris]
        x, y = p[:, :, 0], p[:, :, 1]
        return 0.5 * np.sum(x * np.roll(y, -1, axis=1) - np.roll(x, -1, axis=1) * y, axis=1)

    def triangles(self):
        """Triangulacion para graficar (cada cuadrilatero en dos triangulos) y su elemento."""
        if self.nen == 3:
            return self.tris, np.arange(self.n_elems)
        t = np.vstack([self.tris[:, [0, 1, 2]], self.tris[:, [0, 2, 3]]])
        return t, np.concatenate([np.arange(self.n_elems)] * 2)

    def boundary_edges(self):
        """Aristas que pertenecen a un solo elemento."""
        n = self.nen
        e = np.vstack([self.tris[:, [k, (k + 1) % n]] for k in range(n)])
        es = np.sort(e, axis=1)
        _, idx, cnt = np.unique(es, axis=0, return_index=True, return_counts=True)
        return e[idx[cnt == 1]]

    def find_nodes(self, fn, tol=1e-12):
        x, y = self.nodes[:, 0], self.nodes[:, 1]
        return np.flatnonzero(fn(x, y))


def _grid(xs, ys, keep_cell=None, element="tri"):
    """Malla estructurada de triangulos (diagonales espejadas respecto a x=0 para simetria)
    o de cuadrilateros (element="quad")."""
    nx, ny = len(xs) - 1, len(ys) - 1
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    nodes = np.column_stack([X.ravel(), Y.ravel()])
    nid = lambda i, j: i * (ny + 1) + j
    tris = []
    xc_mid = 0.5 * (xs[0] + xs[-1])
    for i in range(nx):
        for j in range(ny):
            if keep_cell is not None and not keep_cell(i, j):
                continue
            a, b, c, d = nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)
            if element == "quad":
                tris.append([a, b, c, d])
                continue
            xc = 0.5 * (xs[i] + xs[i + 1])
            if xc < xc_mid:
                tris += [[a, b, c], [a, c, d]]
            else:
                tris += [[a, b, d], [b, c, d]]
    tris = np.array(tris, dtype=np.int64)
    used = np.unique(tris)
    remap = -np.ones(len(nodes), dtype=np.int64)
    remap[used] = np.arange(len(used))
    return Mesh(nodes[used], remap[tris])


def rectangle_mesh(x0, x1, y0, y1, nx, ny, element="tri"):
    return _grid(np.linspace(x0, x1, nx + 1), np.linspace(y0, y1, ny + 1), element=element)


def notched_beam_mesh(Dn, m=0.2, aspect=3.5, elems_per_height=31, load_frac=0.1,
                      support_x=1.25, element="tri"):
    """Probeta con muesca del modelo COMSOL (tutorial "notched beam").

    Rectangulo aspect*Dn x Dn centrado en x=0, muesca central de ancho = tamano de
    elemento (eSize = Dn/31) y profundidad am = m*Dn. Grupos de nodos:
      'lip_left', 'lip_right' : labios inferiores de la muesca (para CMOD)
      'support_left', 'support_right' : apoyos inferiores de ancho load_frac*Dn centrados en
                                       x = -/+ support_x*Dn (luz 2.5*Dn, segun capturas COMSOL)
      'load' : superficie superior central de ancho load_frac*Dn
    """
    es = Dn / elems_per_height
    Lx = aspect * Dn
    nx = int(round(Lx / es))
    if nx % 2 == 0:
        nx += 1                       # columna central para la muesca
    xs = np.linspace(-Lx / 2, Lx / 2, nx + 1)
    am = m * Dn
    n1 = max(1, int(round(am / es)))
    n2 = max(1, int(round((Dn - am) / es)))
    ys = np.concatenate([np.linspace(0, am, n1 + 1), np.linspace(am, Dn, n2 + 1)[1:]])
    ic = nx // 2
    mesh = _grid(xs, ys, keep_cell=lambda i, j: not (i == ic and j < n1), element=element)
    x, y = mesh.nodes[:, 0], mesh.nodes[:, 1]
    tol = 1e-9 * Dn
    dx = xs[1] - xs[0]
    ls = load_frac * Dn
    mesh.groups["lip_left"] = np.flatnonzero((np.abs(x + dx / 2) < tol) & (np.abs(y) < tol))
    mesh.groups["lip_right"] = np.flatnonzero((np.abs(x - dx / 2) < tol) & (np.abs(y) < tol))
    xs_ = support_x * Dn
    mesh.groups["support_left"] = np.flatnonzero((np.abs(y) < tol) & (np.abs(x + xs_) <= ls / 2 + tol))
    mesh.groups["support_right"] = np.flatnonzero((np.abs(y) < tol) & (np.abs(x - xs_) <= ls / 2 + tol))
    mesh.groups["load"] = np.flatnonzero((np.abs(y - Dn) < tol) & (np.abs(x) <= ls / 2 + tol))
    mesh.groups["top"] = np.flatnonzero(np.abs(y - Dn) < tol)
    mesh.groups["tip_left"] = np.flatnonzero((np.abs(x + dx / 2) < tol) & (np.abs(y - am) < tol))
    mesh.groups["tip_right"] = np.flatnonzero((np.abs(x - dx / 2) < tol) & (np.abs(y - am) < tol))
    mesh.groups["end_left"] = np.flatnonzero(np.abs(x + Lx / 2) < tol)
    mesh.groups["end_right"] = np.flatnonzero(np.abs(x - Lx / 2) < tol)
    mesh.info = dict(Dn=Dn, am=am, eSize=es, dx=dx, Lx=Lx, load_width=ls)
    return mesh


def split_line(mesh, x0, y_min, tol=None):
    """Duplica los nodos de la recta vertical x = x0 con y >= y_min para abrir una grieta.

    Los elementos cuyo centroide queda a la derecha de la recta pasan a usar los nodos
    duplicados. Devuelve (malla nueva, pares (izq, der) ordenados por y, longitud tributaria
    de cada par)."""
    X = mesh.nodes
    tol = tol if tol is not None else 1e-9 * np.ptp(X[:, 1])
    on = np.flatnonzero((np.abs(X[:, 0] - x0) < tol) & (X[:, 1] >= y_min - tol))
    on = on[np.argsort(X[on, 1])]
    n0 = len(X)
    new_id = {int(a): n0 + k for k, a in enumerate(on)}
    nodes = np.vstack([X, X[on]])
    cells = mesh.tris.copy()
    cen = X[mesh.tris].mean(1)
    right = cen[:, 0] > x0
    for e in np.flatnonzero(right):
        for k in range(cells.shape[1]):
            v = int(cells[e, k])
            if v in new_id:
                cells[e, k] = new_id[v]
    ys = X[on, 1]
    seg = np.diff(ys)
    trib = np.zeros(len(on))
    trib[:-1] += seg / 2
    trib[1:] += seg / 2
    out = Mesh(nodes, cells)
    out.groups = {k: v.copy() for k, v in mesh.groups.items()}
    out.info = dict(getattr(mesh, "info", {}))
    # los grupos de la derecha que tocan la recta pasan a los nodos nuevos
    for k, v in out.groups.items():
        out.groups[k] = np.array([new_id.get(int(a), int(a)) if (k.endswith("right") and int(a) in new_id)
                                  else int(a) for a in v])
    pairs = np.array([(int(a), new_id[int(a)]) for a in on])
    return out, pairs, trib
