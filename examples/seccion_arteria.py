"""Seccion axisimetrica de la arteria (r, z) con las tres capas en deformacion finita.

Uso:  python examples/seccion_arteria.py

1. Pared sana (coronaria y aorta): estiramiento axial in vivo y presion de 0 a 200 mmHg.
   Compara la presion con la solucion semianalitica del tubo grueso incompresible
   p = sum_capas int (s_tt - s_rr)/r dr  y guarda el perfil transmural de s_tt a 120 mmHg.
2. Coronaria con placa blanda en anillo (fibroateroma idealizado de tejido.PLAQUE) a
   120 mmHg: mapa del mayor esfuerzo principal y valores pico por region.
Resultados en examples/resultados_seccion/.
"""
import os
import sys
import time
import warnings
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from arteriafem.problems import artery_section, inflate

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resultados_seccion")
MMHG = 133.322


def p_tubo_grueso(m, ri_def):
    """Presion del tubo grueso incompresible con radio interno deformado ri_def."""
    hg = m.mat.hgo
    Ri, t, lz = m.params["r_i"], m.params["t"], m.params["lam_z"]
    edges = np.cumsum([Ri, *t])
    p = 0.0
    for k in range(3):
        R = np.linspace(edges[k], edges[k + 1], 2001)
        r = np.sqrt(ri_def ** 2 + (R ** 2 - Ri ** 2) / lz)
        lt = r / R
        lr = 1 / (lt * lz)
        F = np.zeros((len(R), 3, 3))
        F[:, 0, 0], F[:, 1, 1], F[:, 2, 2] = lr, lz, lt
        Si, Sv, _ = hg.layers[k].stresses(F)
        S = Si + Sv
        p += np.trapezoid((lt ** 2 * S[:, 2, 2] - lr ** 2 * S[:, 0, 0]) / r, r)
    return p


def elem_avg(m, v):
    return v.reshape(-1, m.nq).mean(1)


def pared_sana():
    rows, perfiles = [], {}
    for art in ("coronaria", "aorta"):
        m = artery_section(art)
        inn = m.mesh.groups["inner"][0]
        P = np.arange(10, 210, 10) * MMHG

        def cb(mm):
            ri = mm.params["r_i"] + mm.u[2 * inn]
            rows.append((art, mm.p_cur / MMHG, ri * 1e3, p_tubo_grueso(mm, ri) / MMHG))
            if abs(mm.p_cur / MMHG - 120) < 1e-6:
                cen = mm.mesh.nodes[mm.mesh.tris].mean(1)
                X = mm.mesh.nodes + mm.u.reshape(-1, 2)
                rc = X[mm.mesh.tris].mean(1)[:, 0]
                sel = cen[:, 1] < cen[:, 1].min() + 1e-12
                stt = elem_avg(mm, mm.sigma[:, 2, 2])
                lay = mm.mesh.layer
                o = np.argsort(rc[sel])
                perfiles[art] = (rc[sel][o] * 1e3, stt[sel][o] / 1e3, lay[sel][o])
        inflate(m, P, callback=cb)
    return rows, perfiles


def placa(mu_lipid=None):
    m = artery_section("coronaria", plaque=True, mu_lipid=mu_lipid)
    t0 = time.time()
    inflate(m, np.arange(5, 125, 5) * MMHG, max_split=8)
    return m, time.time() - t0


def principal_max(sig):
    """Mayor esfuerzo principal de Cauchy en axisimetria (bloque r-z y theta)."""
    a, b, c = sig[:, 0, 0], sig[:, 1, 1], sig[:, 0, 1]
    s1 = 0.5 * (a + b) + np.sqrt(0.25 * (a - b) ** 2 + c ** 2)
    return np.maximum(s1, sig[:, 2, 2])


def main():
    warnings.simplefilter("ignore")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    os.makedirs(OUT, exist_ok=True)
    rows, perfiles = pared_sana()
    np.savetxt(os.path.join(OUT, "inflado_pared_sana.csv"),
               np.array([(0 if a == "coronaria" else 1, p, r, pa) for a, p, r, pa in rows]),
               delimiter=",", comments="",
               header="arteria(0=coronaria;1=aorta),p_mmHg,r_i_mm,p_analitico_mmHg")
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    for k, art in enumerate(("coronaria", "aorta")):
        d = np.array([(p, r, pa) for a, p, r, pa in rows if a == art])
        ax[k].plot(d[:, 1], d[:, 0], "o", label="ArteriaFEM (axisimetrico, F-bar)")
        ax[k].plot(d[:, 1], d[:, 2], "-", label="tubo grueso incompresible")
        ax[k].set(xlabel="radio interno deformado [mm]", ylabel="presion [mmHg]", title=f"{art}: inflado")
        ax[k].legend(fontsize=8)
        ax[k].grid(alpha=0.3)
    names = ["intima", "media", "adventicia"]
    for art, ls in (("coronaria", "-"), ("aorta", "--")):
        r, s, lay = perfiles[art]
        rn = (r - r.min()) / (r.max() - r.min())
        ax[2].plot(rn, s, ls, marker=".", label=art)
    ax[2].set(xlabel="posicion en la pared (0 = luz, 1 = exterior)", ylabel="sigma_tt [kPa]",
              title="esfuerzo circunferencial a 120 mmHg")
    ax[2].legend()
    ax[2].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "pared_sana.png"), dpi=150)
    plt.close(fig)

    m, tsec = placa()
    s1 = elem_avg(m, principal_max(m.sigma)) / 1e3
    stt = elem_avg(m, m.sigma[:, 2, 2]) / 1e3
    lay = m.mesh.layer
    X = (m.mesh.nodes + m.u.reshape(-1, 2)) * 1e3
    polys = X[m.mesh.tris][:, :, ::-1]      # (z, r)
    fig, ax = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
    for a, val, ttl in ((ax[0], s1, "mayor esfuerzo principal [kPa]"),
                        (ax[1], lay.astype(float), "region (0 intima/capa fibrosa, 1 media, 2 adventicia, 3 nucleo lipidico)")):
        pc = PolyCollection(polys, array=val, cmap="viridis" if a is ax[0] else "tab10",
                            edgecolors="face", linewidths=0.2)
        if a is ax[1]:
            pc.set_clim(-0.5, 9.5)
        a.add_collection(pc)
        a.autoscale()
        a.set(ylabel="r [mm]", title=ttl)
        cb = fig.colorbar(pc, ax=a)
        if a is ax[1]:
            cb.remove()          # misma anchura de ejes que el panel de arriba
            a.figure.colorbar(pc, ax=a).ax.set_visible(False)
    ax[1].set_xlabel("z [mm] (z = 0: centro de la placa, simetria)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "placa_coronaria_120mmHg.png"), dpi=150)
    plt.close(fig)
    zc = m.mesh.nodes[m.mesh.tris].mean(1)[:, 1]
    far = zc > 0.8 * zc.max()
    cap = (lay == 0) & (zc < m.params["plaque"]["length"] / 2)
    res = dict(
        tiempo_s=tsec,
        s1_max_capa_fibrosa_kPa=float(s1[cap].max()),
        z_max_capa_fibrosa_mm=float(zc[cap][np.argmax(s1[cap])] * 1e3),
        s1_max_nucleo_kPa=float(s1[lay == 3].max()),
        stt_max_intima_lejos_kPa=float(stt[far & (lay == 0)].max()),
        stt_max_media_lejos_kPa=float(stt[far & (lay == 1)].max()),
        stt_max_media_placa_kPa=float(stt[(lay == 1) & ~far].max()),
    )
    with open(os.path.join(OUT, "placa_resumen.csv"), "w") as f:
        f.write("magnitud,valor\n")
        for k, v in res.items():
            f.write(f"{k},{v:.4g}\n")
    print(res)


if __name__ == "__main__":
    main()
