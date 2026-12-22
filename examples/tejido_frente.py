"""Probeta con muesca en traccion con tejido, recorrida con control por la apertura del frente
de grieta (sigue los retrocesos hasta la rotura completa). Ley cohesiva suave (law="smooth").

Uso:  python examples/tejido_frente.py aorta adventicia circ
      python examples/tejido_frente.py todas
      python examples/tejido_frente.py graficar

Guarda examples/resultados_frente/<arteria>_<capa>_<dir>.csv con CTOD [mm] (primer par),
CMOD [mm], F/A [Pa], fraccion de Gf*area disipada e iteraciones de Newton por paso.
"""
import os
import sys
import time
import warnings
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from arteriafem.problems import tissue_notched_beam

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resultados_frente")
CASES = [(a, c, d) for a in ("coronaria", "aorta") for c in ("intima", "media", "adventicia")
         for d in ("circ", "axial")]


def run(art, lay, dr, max_steps=900):
    warnings.simplefilter("ignore")
    m = tissue_notched_beam(art, lay, dr, law="smooth")
    m.secant_factor = 2
    A = m.params["section"]
    g, c = m.mesh.groups, m.coh
    Etot = m.params["Gf"] * c["A"].sum()
    rows = []
    t0 = time.time()

    def cb(mm):
        u = mm.u
        ctod = u[2 * c["R"][0]] - u[2 * c["L"][0]]
        cmod = u[2 * g["lip_right"][0]] - u[2 * g["lip_left"][0]]
        h = mm.history[-1]
        rows.append((ctod * 1e3, cmod * 1e3, h.force / A, mm.dissipation() / Etot, h.iters))
    try:
        m.run_crack_front(dc0=0.05 * float(c["df"][0]), max_steps=max_steps, callback=cb)
    except RuntimeError as e:
        print("  se detuvo:", e)
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"{art}_{lay}_{dr}.csv")
    np.savetxt(path, np.array(rows), delimiter=",", comments="",
               header="CTOD_mm,CMOD_mm,F_sobre_A_Pa,fraccion_Gf_disipada,iteraciones")
    print(f"  {len(rows)} pasos, {time.time() - t0:.0f} s, disipado {rows[-1][3]:.3f} de Gf*area")
    return path


def graficar():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, 3, figsize=(15, 8))
    summary = ["arteria,capa,direccion,pico_F_A_kPa,CTOD_pico_mm,CMOD_pico_mm,fraccion_Gf_disipada,"
               "pasos,pasos_con_retroceso"]
    for i, art in enumerate(("coronaria", "aorta")):
        for j, lay in enumerate(("intima", "media", "adventicia")):
            ax = axs[i, j]
            for dr, ls in (("circ", "-"), ("axial", "--")):
                f = os.path.join(OUT, f"{art}_{lay}_{dr}.csv")
                if not os.path.exists(f):
                    continue
                d = np.loadtxt(f, delimiter=",", skiprows=1)
                ax.plot(d[:, 1], d[:, 2] / 1e3, ls, label=dr)
                k = int(np.argmax(d[:, 2]))
                back = int(np.sum((np.diff(d[:, 1]) < 0) & (np.diff(d[:, 2]) < 0)))
                summary.append(f"{art},{lay},{dr},{d[k, 2] / 1e3:.1f},{d[k, 0]:.4f},{d[k, 1]:.4f},"
                               f"{d[-1, 3]:.3f},{len(d)},{back}")
            ax.set(title=f"{art} {lay}", xlabel="CMOD [mm]", ylabel="F/A [kPa]")
            ax.grid(alpha=0.3)
            ax.legend()
    fig.suptitle("Traccion SENT con tejido: control por el frente de grieta (ley cohesiva suave)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "curvas_frente.png"), dpi=150)
    with open(os.path.join(OUT, "resumen.csv"), "w") as fh:
        fh.write("\n".join(summary) + "\n")


if __name__ == "__main__":
    if sys.argv[1:] == ["graficar"]:
        graficar()
    else:
        todo = CASES if sys.argv[1:] == ["todas"] else [tuple(sys.argv[1:4])]
        for case in todo:
            print(case, "->", run(*case))
