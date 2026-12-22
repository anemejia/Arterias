"""Efecto de la velocidad de carga con viscoelasticidad finita (Zener de Palomares, tau = 68,5 s).

Uso:  python examples/visco_tejido.py coronaria media circ 7 70 700      (tiempos de ensayo [s])
      python examples/visco_tejido.py coronaria media circ 0             (0 = sin viscosidad)
      python examples/visco_tejido.py graficar

Cada corrida lleva el CTOD de 0 a Dn/4 en el tiempo indicado (velocidad constante) y guarda
examples/resultados_visco/visco_<arteria>_<capa>_<dir>_T<t>s.csv (o _relajado.csv).
"""
import glob
import os
import sys
import warnings
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from arteriafem.problems import tissue_notched_beam

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resultados_visco")


def run(art, lay, dr, Ttot, ns=120):
    warnings.simplefilter("ignore")
    m = tissue_notched_beam(art, lay, dr, visco=Ttot > 0)
    Dn, A = m.params["Dn"], m.params["section"]
    g = m.mesh.groups
    top = 0.25 * Dn
    targets = np.concatenate([np.geomspace(1e-4, 1, 12) * top / ns, np.linspace(top / ns, top, ns)[1:]])
    dts = np.diff(np.concatenate([[0], targets])) * (Ttot / top if Ttot > 0 else 1.0)
    rows = []

    def cb(mm):
        h = mm.history[-1]
        cmod = mm.u[2 * g["lip_right"][0]] - mm.u[2 * g["lip_left"][0]]
        rows.append((mm.time if Ttot > 0 else 0, h.cmod * 1e3, cmod * 1e3, h.force / A, h.d_max))
    try:
        m.run(targets, dts=dts, callback=cb)
    except RuntimeError as e:
        print("  se detuvo:", e)
    os.makedirs(OUT, exist_ok=True)
    tag = "relajado" if Ttot <= 0 else f"T{int(Ttot)}s"
    path = os.path.join(OUT, f"visco_{art}_{lay}_{dr}_{tag}.csv")
    np.savetxt(path, np.array(rows), delimiter=",", comments="", header="t_s,CTOD_mm,CMOD_mm,F_A_Pa,Dmax")
    return path


def graficar():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    files = sorted(glob.glob(os.path.join(OUT, "visco_*_T*s.csv")),
                   key=lambda f: int(f.split("_T")[-1][:-5]))
    rel = glob.glob(os.path.join(OUT, "visco_*_relajado.csv"))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    T, pk = [], []
    for f in files:
        d = np.loadtxt(f, delimiter=",", skiprows=1)
        t = int(f.split("_T")[-1][:-5])
        ax[0].plot(d[:, 1], d[:, 3] / 1e3, label=f"ensayo de {t} s")
        T.append(t)
        pk.append(d[:, 3].max() / 1e3)
    for f in rel:
        d = np.loadtxt(f, delimiter=",", skiprows=1)
        ax[0].plot(d[:, 1], d[:, 3] / 1e3, "k--", label="relajado (sin viscosidad)")
        ax[1].axhline(d[:, 3].max() / 1e3, color="k", ls="--", label="relajado")
    # limite instantaneo: mismo caso sin viscosidad con mu y k1 multiplicados por 1 + beta = 1,57
    # (corrida aparte con overrides; pico 128,9 kPa)
    ax[1].axhline(128.9, color="gray", ls=":", label="instantaneo (HGO x 1,57)")
    ax[0].set(xlabel="CTOD [mm]", ylabel="F/A [kPa]", title="media coronaria, circunferencial")
    ax[0].legend(fontsize=8)
    ax[1].semilogx(np.array(T) / 68.5, pk, "o-", label="viscoelastico")
    ax[1].set(xlabel="tiempo de ensayo / tau", ylabel="pico F/A [kPa]", title="pico segun la velocidad")
    ax[1].legend()
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "visco_velocidad.png"), dpi=150)


if __name__ == "__main__":
    if sys.argv[1:] == ["graficar"]:
        graficar()
    else:
        art, lay, dr = sys.argv[1:4]
        for T in sys.argv[4:]:
            print(run(art, lay, dr, float(T)))
