"""Parametros de tejido por capa para el modelo de deformacion finita (HGO + dano).

Cada entrada guarda la fuente. "supuesto" marca un valor sin dato propio para esa capa y
arteria, tomado de la fuente indicada en la nota. Unidades SI (Pa, J/m^2, grados).

HGO: mu (= 2 C10), k1, k2, kappa (dispersion), beta (angulo de fibras medido desde la
direccion circunferencial).
"""

HGO_PARAMS = {
    # Holzapfel, Sommer, Gasser, Regitnig 2005, Am J Physiol 289:H2048, coronaria humana
    # (valores medios reproducidos en PMC4019736, Tabla 1). Modelo sin dispersion (kappa = 0).
    ("coronaria", "intima"): dict(mu=27.90e3, k1=263.66e3, k2=170.88, kappa=0.0, beta=60.3,
                                  fuente="Holzapfel et al. 2005"),
    ("coronaria", "media"): dict(mu=1.27e3, k1=21.60e3, k2=8.21, kappa=0.0, beta=20.6,
                                 fuente="Holzapfel et al. 2005"),
    ("coronaria", "adventicia"): dict(mu=7.56e3, k1=38.57e3, k2=85.03, kappa=0.0, beta=67.0,
                                      fuente="Holzapfel et al. 2005"),
    # Weisbecker, Pierce, Regitnig, Holzapfel 2012, J Mech Behav Biomed Mater 12:93, aorta
    # toracica humana, medianas (reproducidas en PMC6420364, Tabla 7, con C10 = mu/2).
    ("aorta", "intima"): dict(mu=34e3, k1=4340e3, k2=13.32, kappa=0.20, beta=46.5,
                              fuente="Weisbecker et al. 2012"),
    ("aorta", "media"): dict(mu=28e3, k1=140e3, k2=11.90, kappa=0.21, beta=38.4,
                             fuente="Weisbecker et al. 2012"),
    ("aorta", "adventicia"): dict(mu=20e3, k1=390e3, k2=6.79, kappa=0.23, beta=52.3,
                                  fuente="Weisbecker et al. 2012"),
}

# Resistencia a traccion ft [Pa] por direccion de la probeta
STRENGTH = {
    ("coronaria", "intima"): dict(circ=394e3, axial=391e3, fuente="Holzapfel et al. 2005"),
    ("coronaria", "media"): dict(circ=446e3, axial=419e3, fuente="Holzapfel et al. 2005"),
    ("coronaria", "adventicia"): dict(circ=1430e3, axial=1300e3, fuente="Holzapfel et al. 2005"),
    ("aorta", "intima"): dict(circ=394e3, axial=391e3, supuesto=True,
                              fuente="sin dato en aorta toracica: se usa la intima coronaria"),
    ("aorta", "media"): dict(circ=1474e3, axial=579e3, fuente="Sherifova et al. 2019"),
    ("aorta", "adventicia"): dict(circ=3880e3, axial=3880e3, supuesto=True,
                                  fuente="Kozun et al. 2013 (solo circunferencial)"),
}

# Energia de fractura Gf [J/m^2]
FRACTURE_ENERGY = {
    ("coronaria", "intima"): dict(circ=20.7, axial=20.7, fuente="Wang et al. 2013 (axial)"),
    ("coronaria", "media"): dict(circ=10.3, axial=10.3, fuente="Wang et al. 2013 (axial)"),
    ("coronaria", "adventicia"): dict(circ=33.2, axial=33.2, supuesto=True,
                                      fuente="sin dato: valor del .mph de la coronaria"),
    ("aorta", "intima"): dict(circ=42.3, axial=42.3, supuesto=True,
                              fuente="sin dato: valor del .mph de la aorta"),
    ("aorta", "media"): dict(circ=107.0, axial=124.5,
                             fuente="Pasta et al. (aorta toracica ascendente, punto medio)"),
    ("aorta", "adventicia"): dict(circ=42.3, axial=42.3, supuesto=True,
                                  fuente="sin dato: valor del .mph de la aorta"),
}

# Viscoelasticidad finita (Zener): beta = E1/Einf, tau [s], de Palomares-Ruiz et al. 2015
# (pared completa: E1 = 0,68 MPa, E2 = 0,39 MPa, alpha = 0,4028 -> tau ~ 68 s)
VISCO = (0.39 / 0.68, 68.5)

ARTERY_D0 = {"aorta": 3.14e-3, "coronaria": 1.56e-3}

# Geometria de la pared (configuracion sin carga) y estiramiento axial in vivo.
# r_i: radio interno; espesores por capa [m].
WALL_GEOMETRY = {
    # Cardoso et al. 2014 (J Biomech; PMC4019736): modelo idealizado de coronaria,
    # luz 1,6 mm de radio, I/M/A = 0,2/0,4/0,3 mm. lam_z supuesto (sin dato en la fuente).
    "coronaria": dict(r_i=1.6e-3, t=(0.2e-3, 0.4e-3, 0.3e-3), lam_z=1.1, supuesto_lam_z=True,
                      fuente="Cardoso et al. 2014"),
    # Aorta del articulo (D = 25 mm). Pared de 1,5 mm (Liang et al. 2017) repartida
    # 18,53/45,56/35,91 % (Weisbecker et al. 2012), ambos citados en PMC6420364;
    # lam_z = 1,2 (Guo y Kassab 2003, citado ahi mismo).
    "aorta": dict(r_i=12.5e-3, t=(0.2780e-3, 0.6834e-3, 0.5386e-3), lam_z=1.2,
                  fuente="Liang 2017; Weisbecker 2012; Guo y Kassab 2003"),
}

# Placa blanda (fibroateroma idealizado, Cardoso et al. 2014): longitud axial 10 mm, la luz
# baja de 1,6 a 1,0 mm de radio, capa fibrosa de 0,1 mm. Nucleo lipidico casi incompresible
# muy blando; Cardoso lo trata como fluido (K = 5 kPa) y Lisicky et al. 2020 (PLOS ONE)
# varian c10 entre 0,1 y 50 kPa. Se usa neo-Hooke con mu = 2 c10 = 20 kPa (supuesto dentro
# de ese rango; con c10 = 1 kPa la malla de 6 filas no llega a 120 mmHg); la capa fibrosa usa
# el HGO de la intima (supuesto).
PLAQUE = dict(length=10e-3, stenosis=0.6e-3, cap=0.1e-3, mu_lipid=20e3, supuesto_mu=True,
              fuente="Cardoso et al. 2014; Lisicky et al. 2020")
