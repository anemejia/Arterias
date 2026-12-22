"""Corre la probeta de adventicia de aorta con los parametros del .mph y la compara
con la curva exportada de COMSOL (externa52_aorta.txt).

Uso:  python examples/comparar_comsol.py ruta/a/curva_comsol.txt [ruta/a/externa_52_aorta.mph]

Si se da el .mph, se usa exactamente la malla de COMSOL.
"""
import sys
import warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from arteriafem.problems import notched_beam_model, COMSOL_CASES

warnings.simplefilter("ignore")
ref = np.loadtxt(sys.argv[1], comments="%")          # col 0: CMOD [mm], col 1: load/loadSurf^2 [Pa]
mesh = sys.argv[2] if len(sys.argv) > 2 else None
m = notched_beam_model(**COMSOL_CASES["adventicia_aorta"], mesh=mesh)
ls = m.params["load_width"]
cm = np.concatenate([np.linspace(0, ref[5, 0], 20)[1:], np.linspace(ref[5, 0], ref[-1, 0], 150)[1:]]) * 1e-3
try:
    m.run(cm, control="cmod")
except RuntimeError as e:
    print("Aviso:", e)
x = np.array([h.cmod for h in m.history]) * 1e3
p = np.array([h.force for h in m.history]) / (ls * m.t)
np.savetxt("comparacion_adventicia_aorta.csv", np.column_stack([x, p]), delimiter=",",
           header="CMOD_mm,traccion_Pa", comments="")
fig, ax = plt.subplots(figsize=(6.4, 4))
ax.plot(ref[:, 0], ref[:, 1] / 1e6, color="#888888", lw=2, label="COMSOL 5.6")
ax.plot(x, p / 1e6, color="#1f5fa8", lw=2, label="ArteriaFEM")
ax.set_xlabel("CMOD (mm)")
ax.set_ylabel("Carga / loadSurf² (MPa)")
ax.set_title("Adventicia de aorta, probeta con muesca")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig("comparacion_adventicia_aorta.png", dpi=150)
print("Pico COMSOL %.2f MPa, pico ArteriaFEM %.2f MPa" % (ref[:, 1].max() / 1e6, p.max() / 1e6))
