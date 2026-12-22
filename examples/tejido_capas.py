"""Corre la probeta con muesca en traccion con parametros de tejido para una capa.

Uso:  python examples/tejido_capas.py coronaria media circ
      python examples/tejido_capas.py todas          (los 12 casos, uno tras otro)

Guarda examples/resultados_tejido/<arteria>_<capa>_<direccion>.csv con
CTOD [mm], CMOD [mm], F/A [Pa] (fuerza sobre la seccion Dn*Dn/8) y D maximo de la zona cohesiva.
"""
import os
import sys
import warnings
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from arteriafem.problems import tissue_notched_beam

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resultados_tejido")
CASES = [(a, c, d) for a in ("coronaria", "aorta") for c in ("intima", "media", "adventicia")
         for d in ("circ", "axial")]


def run(artery, layer, direction, ctod_max_frac=1.0, nsteps=150):
    warnings.simplefilter("ignore")
    m = tissue_notched_beam(artery, layer, direction, test="tension", control="ctod")
    Dn, A = m.params["Dn"], m.params["section"]
    top = ctod_max_frac * Dn
    targets = np.concatenate([np.geomspace(1e-4, 1, 12) * top / nsteps,
                              np.linspace(top / nsteps, top, nsteps)[1:]])
    g = m.mesh.groups
    rows = []

    def cb(mm):
        h = mm.history[-1]
        cmod = mm.u[2 * g["lip_right"][0]] - mm.u[2 * g["lip_left"][0]]
        rows.append((h.cmod * 1e3, cmod * 1e3, h.force / A, h.d_max))
    try:
        m.run(targets, callback=cb)
    except RuntimeError as e:
        print("  se detuvo:", e)
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"{artery}_{layer}_{direction}.csv")
    np.savetxt(path, np.array(rows), delimiter=",", comments="",
               header="CTOD_mm,CMOD_mm,F_sobre_A_Pa,Dmax_cohesivo")
    return path


if __name__ == "__main__":
    todo = CASES if sys.argv[1:] == ["todas"] else [tuple(sys.argv[1:4])]
    for case in todo:
        print(case, "->", run(*case))
