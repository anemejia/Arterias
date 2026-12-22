"""Lectura de la malla guardada dentro de un archivo .mph de COMSOL (formato mphbin).

Solo se usa para validar contra COMSOL con exactamente la misma malla. El formato se dedujo
del archivo mesh1.mphbin de COMSOL 5.6:
  - coordenadas: matriz 2 x N guardada por filas (fila x, luego fila y), cada fila con su largo;
  - cada tipo de elemento: nombre (largo + un entero por caracter), nodos por elemento y una
    matriz nodos x elementos guardada por filas;
  - los cuadrilateros de COMSOL ordenan sus nodos en forma tensorial (0,1,2,3) = (abajo-izq,
    abajo-der, arriba-izq, arriba-der), asi que se reordenan a (0,1,3,2) antihorario.
Las coordenadas vienen en la unidad de longitud del modelo (mm en estos archivos).
"""
import struct
import zipfile
import numpy as np

from .mesh import Mesh


def _ints(b, off):
    return np.frombuffer(b, "<i4", (len(b) - off) // 4, off)


def read_mphbin_mesh(data):
    b = data
    head = b"".join(struct.pack("<i", ord(c)) for c in "Mesh")
    p = b.find(struct.pack("<i", 4) + head)
    if p < 0:
        raise ValueError("No se encontro el objeto Mesh")
    p += 4 + 16
    # cabecera de coordenadas: [npts, indice minimo = 0, filas = 2, largo = npts]
    # (puede no estar alineada a 4 bytes, por eso se busca byte a byte)
    for s in range(p, p + 200):
        npts, low, nrows, nlen = struct.unpack("<4i", b[s:s + 16])
        if low == 0 and nrows == 2 and nlen == npts and npts > 2:
            break
    else:
        raise ValueError("No se encontro la cabecera de coordenadas")
    p0 = s + 16
    x = np.frombuffer(b, "<f8", npts, p0)
    p1 = p0 + 8 * npts
    assert struct.unpack("<i", b[p1:p1 + 4])[0] == npts
    y = np.frombuffer(b, "<f8", npts, p1 + 4)
    nodes = np.column_stack([x, y]).astype(float)

    cells = {}
    for name, nen in (("tri", 3), ("quad", 4)):
        pat = struct.pack("<i", len(name)) + b"".join(struct.pack("<i", ord(c)) for c in name)
        q = b.find(pat)
        if q < 0:
            continue
        iv = _ints(b, q + len(pat))
        npe, ne = int(iv[0]), int(iv[1])
        rows, j = [], 1
        for _ in range(npe):
            assert iv[j] == ne
            rows.append(iv[j + 1:j + 1 + ne])
            j += 1 + ne
        el = np.stack(rows, 1).astype(np.int64)
        if name == "quad":
            el = el[:, [0, 1, 3, 2]]
        cells[name] = el
    return nodes, cells


def load_comsol_mesh(mph_path, mesh_entry="mesh1.mphbin", length_scale=1e-3):
    """Devuelve un Mesh (en metros) con la malla de cuadrilateros (o triangulos) del .mph."""
    with zipfile.ZipFile(mph_path) as z:
        data = z.read(mesh_entry)
    nodes, cells = read_mphbin_mesh(data)
    el = cells.get("quad", cells.get("tri"))
    if el is None:
        raise ValueError("La malla no tiene triangulos ni cuadrilateros")
    mesh = Mesh(nodes * length_scale, el)
    A = mesh.areas()
    if np.any(A <= 0):
        mesh.tris = mesh.tris[:, ::-1].copy()
    return mesh


def notched_beam_groups(mesh, Dn, load_frac=0.1, support_x=1.25):
    """Grupos de nodos de la probeta (labios, apoyos y carga) sobre una malla cualquiera."""
    x, y = mesh.nodes[:, 0], mesh.nodes[:, 1]
    tol = 1e-6 * Dn
    ls = load_frac * Dn
    bottom = np.abs(y) < tol
    # labios: los dos nodos de la boca de la muesca, los mas cercanos a x = 0 en y = 0
    xb = np.where(bottom, x, np.inf)
    left = np.flatnonzero(bottom & (x < 0))
    right = np.flatnonzero(bottom & (x > 0))
    lip_l = left[np.argmax(x[left])]
    lip_r = right[np.argmin(x[right])]
    xs = support_x * Dn
    g = {
        "lip_left": np.array([lip_l]),
        "lip_right": np.array([lip_r]),
        "support_left": np.flatnonzero(bottom & (np.abs(x + xs) <= ls / 2 + tol)),
        "support_right": np.flatnonzero(bottom & (np.abs(x - xs) <= ls / 2 + tol)),
        "load": np.flatnonzero((np.abs(y - Dn) < tol) & (np.abs(x) <= ls / 2 + tol)),
        "top": np.flatnonzero(np.abs(y - Dn) < tol),
    }
    mesh.groups.update(g)
    mesh.info = dict(Dn=Dn, am=None, eSize=Dn / 31, dx=x[lip_r] - x[lip_l], Lx=x.max() - x.min(),
                     load_width=ls)
    return mesh
