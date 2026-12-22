"""Historia de convergencia de Newton para la adventicia de aorta (parametros actuales del .mph).

Uso:  python examples/convergencia.py
Genera convergencia_adventicia_aorta.png y .csv (paso, iteracion, residuo relativo, secante).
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
m = notched_beam_model(**COMSOL_CASES["adventicia_aorta"])
cm = np.concatenate([np.linspace(0, 0.005, 30)[1:], np.linspace(0.005, 0.30, 300)[1:]]) * 1e-3
try:
    m.run(cm, control="cmod")
except RuntimeError as e:
    print("Se detuvo:", e)
log = np.array(m.residual_log, dtype=float)
nconv = len(m.history)
cmods = np.array([h.cmod for h in m.history]) * 1e3
np.savetxt("convergencia_adventicia_aorta.csv", log, delimiter=",",
           header="paso,iteracion,residuo_relativo,secante", comments="")
np.savetxt("convergencia_pasos.csv", np.column_stack([np.arange(1, nconv + 1), cmods,
           [h.iters for h in m.history]]), delimiter=",", header="paso,CMOD_mm,iteraciones", comments="")
last_cmod = cmods[-1]
ok = log[:, 0] <= nconv                       # solo los pasos que convergieron
print("CMOD alcanzado: %.4f mm en %d pasos, %d iteraciones (%d en pasos convergidos)"
      % (last_cmod, nconv, len(log), ok.sum()))
log = log[ok]

fig, ax = plt.subplots(figsize=(7.5, 4))
k = np.arange(1, len(log) + 1)
steps = log[:, 0].astype(int)
for st in np.unique(steps):
    sel = steps == st
    ax.plot(k[sel], log[sel, 2], color="#1f5fa8", lw=0.9, marker="." if sel.sum() == 1 else None, ms=3)
sec = log[:, 3] > 0
if sec.any():
    ax.plot(k[sec], log[sec, 2], ".", color="#c2571a", ms=3, label="tangente secante (respaldo)")
ax.axhline(1e-6, color="#888888", lw=1, ls="--")
ax.text(k[-1], 1.5e-6, "tolerancia 10⁻⁶", ha="right", va="bottom", fontsize=8, color="#555555")
# donde se detiene COMSOL (CMOD = 0.059 mm)
st059 = int(np.argmax(cmods >= 0.059)) + 1
k059 = k[steps <= st059][-1]
ax.axvline(k059, color="#444444", lw=1)
ax.text(k059, 3, " COMSOL se detiene\n (CMOD = 0,059 mm)", fontsize=8, va="top", color="#444444")
ax.set_yscale("log")
ax.set_xlabel("Número de iteración acumulado")
ax.set_ylabel("Residuo relativo ‖R‖/‖F‖")
ax.set_title("ArteriaFEM, adventicia de aorta: %d pasos convergidos hasta CMOD = %.3f mm"
             % (nconv, last_cmod), fontsize=10)
ax.spines[["top", "right"]].set_visible(False)
if sec.any():
    ax.legend(frameon=False)
fig.tight_layout()
fig.savefig("convergencia_adventicia_aorta.png", dpi=150)
