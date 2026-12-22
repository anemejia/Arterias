"""Problemas predefinidos: la probeta con muesca de los modelos COMSOL."""
import numpy as np
from .mesh import notched_beam_mesh
from .material import Material, Elastic, Damage
from .fem import Model

# Parametros leidos de los archivos .mph (COMSOL 5.6)
COMSOL_CASES = {
    "adventicia_aorta": dict(D0=3.14e-3, E=30e9, nu=0.49, ft=0.85e6, Gf=42.3,
                             mph="externa_52_aorta.mph", curve="externa52_aorta.txt"),
    "adventicia_coronaria": dict(D0=1.56e-3, E=30e9, nu=0.49, ft=1.5e6, Gf=33.2,
                                 mph="externa_35_sin_vr3_coronarias.mph", curve=None),
}


def notched_beam_model(D0, E, nu, ft, Gf, n=2, m=0.2, law="exponential", visco=None,
                       elems_per_height=31, mode="plane_stress", element="quad",
                       band_width="side", mesh=None, supports="rigid", **_):
    """Probeta en flexion de tres puntos con control por CMOD, como el tutorial de COMSOL.

    Replica el .mph: esfuerzo plano con espesor Dn/8, apoyos inferiores de ancho Dn/10
    centrados en x = -/+1.25*Dn (conectores rigidos 1 y 2: el izquierdo fija x e y, el
    derecho fija y) y carga en la cara superior central de ancho Dn/10.
    Los apoyos son conectores rigidos con giro libre (supports="rigid", como COMSOL);
    supports="fixed" fija uy en todo el segmento (sin giro), que da un pico 5-8 % mayor.
    Por defecto usa cuadrilateros Q1 y el ancho de banda de COMSOL (h = sqrt(A) en
    cuadrilateros, sqrt(2A) en triangulos). Con mesh=ruta al .mph se usa la malla exacta
    de COMSOL: pico +0.06 %, L2 0.13 % frente a la curva recalculada.
    La fuerza resultante (Model.lam) sale en N.
    """
    Dn = D0 / 2 ** (n - 1)
    if mesh is None:
        mesh = notched_beam_mesh(Dn, m=m, elems_per_height=elems_per_height, element=element)
    elif isinstance(mesh, str):   # ruta a un .mph: usar exactamente la malla de COMSOL
        from .comsol_io import load_comsol_mesh, notched_beam_groups
        mesh = notched_beam_groups(load_comsol_mesh(mesh), Dn)
    mat = Material(visco if visco is not None else Elastic(E), nu, Damage(ft, Gf, law))
    model = Model(mesh, mat, mode=mode, thickness=Dn / 8, band_width=band_width)
    g = mesh.groups
    if supports == "rigid":     # conectores rigidos como en COMSOL (giro libre)
        model.rigid_connector(g["support_left"], fix_x=True, fix_y=True)
        model.rigid_connector(g["support_right"], fix_y=True)
    else:                       # uy = 0 en todo el segmento (sin giro)
        model.fix(g["support_left"], comps=(1,))
        model.fix(g["support_right"], comps=(1,))
        xl = mesh.nodes[g["support_left"], 0]
        model.fix([g["support_left"][np.argmin(np.abs(xl - xl.mean()))]], comps=(0,))
    model.edge_load(g["load"], (0.0, -1.0), scale_total=-1.0)   # suma -1 N en y
    model.f_ref *= -1 if model.f_ref[1::2].sum() > 0 else 1
    model.set_cmod(g["lip_left"][0], g["lip_right"][0])
    model.params = dict(mesh.info, maxCMOD=Dn / (400 * n))
    return model


def tissue_notched_beam(artery, layer, direction="circ", law="exponential", visco=False,
                        n=2, m=0.2, elems_per_height=31, element="quad", supports="rigid",
                        mesh=None, overrides=None, rigid_load=True, test="tension",
                        control="ctod", fracture="cohesive", delta0_ratio=0.01):
    """Probeta con muesca de tejido arterial en deformacion finita (HGO + dano crack band).

    Misma geometria, apoyos y control por CMOD que el modelo COMSOL, con los parametros de
    `tejido.py` para la capa y arteria. direction = "circ" (eje x de la probeta en direccion
    circunferencial) o "axial". visco=True agrega el Zener finito de Palomares.
    test="tension": probeta con muesca lateral en traccion (SENT): extremo izquierdo fijo en x,
    extremo derecho tirado con una mordaza rigida que puede girar; es la recomendada para
    tejido. test="bending": flexion en tres puntos como el .mph; en las capas muy blandas
    la carga y los apoyos aplastan el tejido antes de que abra la grieta.
    rigid_load=True (flexion) aplica la carga con una placa rigida.
    control="cmod" (apertura en la boca de la muesca) o "ctod" (apertura en la punta de la
    muesca, mas estable cuando la grieta arranca de golpe).
    fracture="cohesive": zona cohesiva en la recta de la grieta (x = +dx/2, desde la punta de
    la muesca hasta la cara superior) con la misma ft y Gf; el tejido queda hiperelastico.
    Es la opcion para tejido: con l_ch del orden de la probeta, el crack band obliga a los
    elementos de la banda a estirarse varias veces su longitud. fracture="crack_band" usa
    el dano por elemento en todo el dominio.
    overrides: dict para cambiar mu, k1, k2, kappa, beta, ft o Gf."""
    from .tejido import HGO_PARAMS, STRENGTH, FRACTURE_ENERGY, VISCO, ARTERY_D0
    from .hyper import HGO, FiniteMaterial
    from .finite import FiniteModel
    from .material import Damage
    key = (artery, layer)
    p = dict(HGO_PARAMS[key])
    p["ft"] = STRENGTH[key][direction]
    p["Gf"] = FRACTURE_ENERGY[key][direction]
    p.update(overrides or {})
    D0 = ARTERY_D0[artery]
    Dn = D0 / 2 ** (n - 1)
    if mesh is None:
        mesh = notched_beam_mesh(Dn, m=m, elems_per_height=elems_per_height, element=element)
    hgo = HGO(p["mu"], p["k1"], p["k2"], beta=p["beta"], kappa=p["kappa"], name=f"{layer} {artery}")
    pairs = None
    if fracture == "cohesive":
        from .mesh import split_line
        mesh, pairs, trib = split_line(mesh, mesh.info["dx"] / 2, mesh.info["am"])
        mat = FiniteMaterial(hgo, visco=VISCO if visco else None)
    else:
        mat = FiniteMaterial(hgo, damage=Damage(p["ft"], p["Gf"], law), visco=VISCO if visco else None)
    model = FiniteModel(mesh, mat, mode="plane_stress", thickness=Dn / 8,
                        fiber_reference="x" if direction == "circ" else "y")
    if pairs is not None:
        model.add_cohesive(pairs, trib, p["ft"], p["Gf"], law=law, delta0_ratio=delta0_ratio)
    g = mesh.groups
    if test == "tension":
        model.rigid_connector(g["end_left"], fix_x=True, fix_y=True)
        model.rigid_connector(g["end_right"])
        model.edge_load(g["end_right"], (1.0, 0.0), scale_total=1.0)    # suma 1 N en x
        model.params = dict(mesh.info, load_area=Dn * Dn / 8)
    else:
        if supports == "rigid":
            model.rigid_connector(g["support_left"], fix_x=True, fix_y=True)
            model.rigid_connector(g["support_right"], fix_y=True)
        else:
            model.fix(g["support_left"], comps=(1,))
            model.fix(g["support_right"], comps=(1,))
            xl = mesh.nodes[g["support_left"], 0]
            model.fix([g["support_left"][np.argmin(np.abs(xl - xl.mean()))]], comps=(0,))
        model.edge_load(g["load"], (0.0, -1.0), scale_total=-1.0)
        model.f_ref *= -1 if model.f_ref[1::2].sum() > 0 else 1
        if rigid_load:
            model.rigid_connector(g["load"])
    if control == "ctod":
        if pairs is not None:       # apertura del primer par cohesivo (punta de la muesca)
            model.set_cmod(pairs[0][0], pairs[0][1])
        else:
            model.set_cmod(g["tip_left"][0], g["tip_right"][0])
    else:
        model.set_cmod(g["lip_left"][0], g["lip_right"][0])
    model.params = dict(mesh.info, **p, D0=D0, artery=artery, layer=layer, direction=direction,
                        test=test, section=Dn * Dn / 8)
    return model


def artery_section(artery, plaque=False, lam_z=None, n_rad=(6, 6, 5), n_z=None, length=None,
                   mu_lipid=None, overrides=None, bulk_factor=1e4, fbar=True):
    """Seccion axisimetrica (r, z) de la pared arterial con sus tres capas en deformacion finita.

    Capas I/M/A con el HGO de `tejido.py` (fibras en el plano theta-z a +/- beta de la
    direccion circunferencial). Cara z = 0 fija en z (plano de simetria), cara z = L con
    desplazamiento axial (lam_z - 1) L impuesto (control "disp" con factor 0..1), y presion
    seguidora en la luz (model.p_cur). plaque=True agrega el fibroateroma idealizado en
    anillo de `tejido.PLAQUE` centrado en z = 0 (se modela la mitad por simetria): la intima
    se engrosa hacia la luz con perfil coseno, el nucleo lipidico ocupa ese engrosamiento
    salvo la capa fibrosa y los hombros. mesh.layer: 0 intima/capa fibrosa, 1 media,
    2 adventicia, 3 nucleo lipidico."""
    from .tejido import HGO_PARAMS, WALL_GEOMETRY, PLAQUE
    from .hyper import HGO, LayeredHGO, FiniteMaterial
    from .finite import FiniteModel
    from .mesh import Mesh
    geo = WALL_GEOMETRY[artery]
    lam_z = geo["lam_z"] if lam_z is None else lam_z
    ri, (tI, tM, tA) = geo["r_i"], geo["t"]
    pl = dict(PLAQUE)
    if mu_lipid is not None:
        pl["mu_lipid"] = mu_lipid
    if length is None:
        length = 1.5 * pl["length"] if plaque else tI + tM + tA
    if n_z is None:
        n_z = 60 if plaque else 2
    half = pl["length"] / 2
    if plaque:     # malla axial mas fina sobre la placa
        z1 = np.linspace(0, half, int(0.6 * n_z) + 1)
        z2 = np.linspace(half, length, n_z - int(0.6 * n_z) + 1)[1:]
        zs = np.concatenate([z1, z2])
    else:
        zs = np.linspace(0, length, n_z + 1)

    def bump(z):
        return np.where(np.abs(z) < half, 0.5 * (1 + np.cos(np.pi * z / half)), 0.0)

    s_I = np.linspace(0, 1, n_rad[0] + 1)
    rM = np.linspace(ri + tI, ri + tI + tM, n_rad[1] + 1)[1:]
    rA = np.linspace(ri + tI + tM, ri + tI + tM + tA, n_rad[2] + 1)[1:]
    nodes, idx = [], {}
    for j, z in enumerate(zs):
        r_in = ri - (pl["stenosis"] * bump(z) if plaque else 0.0)
        col = np.concatenate([r_in + (ri + tI - r_in) * s_I, rM, rA])
        for i, r in enumerate(col):
            idx[i, j] = len(nodes)
            nodes.append((r, z))
    nodes = np.array(nodes)
    nr = len(s_I) + len(rM) + len(rA) - 1
    cells, layer = [], []
    for j in range(len(zs) - 1):
        for i in range(nr):
            cells.append([idx[i, j], idx[i + 1, j], idx[i + 1, j + 1], idx[i, j + 1]])
            layer.append(0 if i < n_rad[0] else (1 if i < n_rad[0] + n_rad[1] else 2))
    cells, layer = np.array(cells), np.array(layer)
    mesh = Mesh(nodes, cells)
    if plaque:
        cen = nodes[cells].mean(1)
        r_in_c = ri - pl["stenosis"] * bump(cen[:, 1])
        core = ((layer == 0) & (bump(cen[:, 1]) > 0.25) & (cen[:, 0] > r_in_c + pl["cap"])
                & (cen[:, 0] < ri))
        layer[core] = 3
    mesh.layer = layer
    mesh.groups = dict(inner=np.array([idx[0, j] for j in range(len(zs))]),
                       bottom=np.array([idx[i, 0] for i in range(nr + 1)]),
                       top=np.array([idx[i, len(zs) - 1] for i in range(nr + 1)]))
    mesh.info = dict(r_i=ri, t=(tI, tM, tA), length=length, zs=zs)
    hs = []
    for lay in ("intima", "media", "adventicia"):
        p = dict(HGO_PARAMS[(artery, lay)])
        p.update((overrides or {}).get(lay, {}))
        hs.append(HGO(p["mu"], p["k1"], p["k2"], beta=p["beta"], kappa=p["kappa"],
                      K=bulk_factor * (p["mu"] + p["k1"]), name=f"{lay} {artery}"))
    hs.append(HGO(pl["mu_lipid"], 0.0, K=bulk_factor * pl["mu_lipid"], name="nucleo lipidico"))
    mat = FiniteMaterial(LayeredHGO(hs, name=f"pared {artery}"))
    model = FiniteModel(mesh, mat, mode="axisym", fbar=fbar)
    # el residuo sube en las primeras iteraciones (fibras exponenciales): la busqueda lineal
    # solo rechaza estados no validos (J <= 0), no exige que el residuo baje
    model.line_search, model.ls_monotone = 8, False
    model.fix(mesh.groups["bottom"], comps=(1,))
    model.prescribe(mesh.groups["top"], 1, (lam_z - 1) * length)
    inn = mesh.groups["inner"]
    model.add_pressure(np.stack([inn[:-1], inn[1:]], 1))
    model.params = dict(artery=artery, r_i=ri, t=(tI, tM, tA), lam_z=lam_z, length=length,
                        plaque=pl if plaque else None)
    return model


def inflate(model, pressures, stretch_steps=20, callback=None, tol=1e-6, maxit=40, max_split=6):
    """Estira la seccion hasta lam_z y luego la infla siguiendo la lista de presiones [Pa].

    Predictores: en el estiramiento, el campo homogeneo incompresible (u_z = (lam-1) z,
    u_r = (lam^(-1/2) - 1) r); en la presion, extrapolacion lineal de los dos pasos
    anteriores. Si Newton no converge, el paso se divide en dos (hasta max_split veces)."""
    X = model.mesh.nodes
    lz_end = model.params["lam_z"]
    model.p_cur = 0.0

    def hom(t):
        lz = 1 + (lz_end - 1) * t
        g = np.zeros(model.ndof)
        g[0::2] = X[:, 0] * (1 / np.sqrt(lz) - 1)
        g[1::2] = X[:, 1] * (lz - 1)
        return g

    def solve(t, p, guess):
        model.p_cur = p
        u_save = model.u
        model.u = guess
        res = model._newton(t, 1.0, "disp", tol, maxit)
        model.u = u_save
        return res

    def step(t0, t1, p0, p1, u0, u_prev, splits):
        if p1 == p0:          # estiramiento: incremento homogeneo sobre el estado anterior
            g = u0 + hom(t1) - hom(t0)
        else:                 # presion: extrapolacion lineal
            g = u0 + (u0 - u_prev) if u_prev is not None else u0.copy()
        res = solve(t1, p1, g)
        if res is None:
            if splits == 0:
                raise RuntimeError(f"Newton no convergio (t = {t1:.3g}, p = {p1:.4g} Pa)")
            tm, pm = 0.5 * (t0 + t1), 0.5 * (p0 + p1)
            step(t0, tm, p0, pm, u0, u_prev, splits - 1)
            step(tm, t1, pm, p1, model.u, u0, splits - 1)
            return
        model._accept(res, 1.0, t1)

    t_prev = 0.0
    for t in np.linspace(0, 1, stretch_steps + 1)[1:]:
        step(t_prev, t, 0.0, 0.0, model.u.copy(), None, max_split)
        t_prev = t
    p_prev, u_prev = 0.0, None
    for p in pressures:
        u0 = model.u.copy()
        step(1.0, 1.0, p_prev, float(p), u0, u_prev, max_split)
        u_prev, p_prev = u0, float(p)
        model.p_cur = float(p)
        if callback is not None:
            callback(model)
    return model
