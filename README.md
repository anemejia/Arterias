# ArteriaFEM

Solver de elementos finitos propio para la fractura de las capas arteriales (íntima, media y adventicia).
Implementa la formulación del documento "Formulación matemática del modelo de fractura arterial".

## Qué tiene (versión 0.5)

- Elementos triangulares lineales (P1) y cuadriláteros bilineales (Q1, 2×2 puntos de Gauss), estos últimos como la malla mapeada de COMSOL.
- Esfuerzo plano, deformación plana y axisimetría (cuadratura de 3 puntos en axisimetría).
- Materiales: elástico, Zener clásico (integración exacta) y Zener fraccional (Grünwald-Letnikov).
  Las constantes de Palomares-Ruiz et al. 2015 vienen en `FractionalZener.from_palomares()`.
- Daño escalar con criterio de Rankine y regularización crack band, ablandamiento exponencial
  (el de COMSOL) o lineal.
- Newton-Raphson con tangente consistente y búsqueda lineal, respaldo con tangente secante y partición del paso.
- Control por apertura de la muesca (CMOD) o por desplazamiento.
- La probeta con muesca del tutorial de COMSOL con los parámetros leídos de los .mph (`arteriafem/problems.py`).
- Apoyos como conectores rígidos con giro libre (`Model.rigid_connector`), igual que en COMSOL.
- Lector de la malla guardada dentro de un .mph (`arteriafem/comsol_io.py`): `notched_beam_model(..., mesh="ruta.mph")`.
- Deformación finita con Holzapfel (HGO), viscoelasticidad finita y zona cohesiva (versión 0.4).
- Longitud de arco: control por disipación y control por la apertura del frente de grieta, que sigue los retrocesos hasta la rotura completa (versión 0.5).
- Sección axisimétrica de la pared con sus tres capas, presión seguidora, F-bar y placa blanda en anillo (versión 0.5).

## Instalación en Windows

1. Instala Python 3.11 o más nuevo desde python.org (marca "Add Python to PATH").
2. En una terminal, dentro de esta carpeta:

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Interfaz gráfica

Doble clic en `ArteriaFEM.bat`, o en la terminal:

```
python -m arteriafem.gui
```

Eliges un caso (los de los .mph o uno propio), el modelo de material (elástico, Zener o Zener fraccional),
la ley de ablandamiento y la carga. "Calcular" dibuja la curva carga-CMOD en vivo y, al terminar, el campo
de daño. "Cargar curva COMSOL" superpone un .txt exportado de COMSOL. "Exportar CSV" y "Guardar figura"
guardan los resultados.

## Uso por scripts

```
python -m pytest tests            # pruebas de verificación (nivel 1)
python examples/comparar_comsol.py examples\datos_comsol\externa52_aorta_recalculada_2026-12-19.txt "C:\tesis_mejia\resultados comsol\externa_52_aorta.mph"
```

## Validación contra COMSOL (nivel 2)

Adventicia de aorta con los parámetros actuales del .mph (ft = 0,85 MPa, Gf = 42,3 J/m²), recalculada en
COMSOL el 19 de diciembre de 2026 (`examples/datos_comsol/`). Figura: `examples/validacion_adventicia_aorta.png`.

El modelo replica las ecuaciones de la documentación de COMSOL 5.6 (Structural Mechanics, Damage Models):
deformación equivalente de Rankine ε_eq = ⟨σ_p1⟩/E con el esfuerzo sin dañar, ablandamiento exponencial
d = 1 − (ε₀/κ)·exp(−(κ−ε₀)/(ε_f−ε₀)), ε_f = G_f/(σ_ts·h_cb) + ε₀/2, y ancho de banda h_cb = √a en
cuadriláteros (√(2a) en triángulos). Los apoyos son conectores rígidos que pueden girar.

| Configuración | Pico (COMSOL 4,08 MPa) | Error L² de la curva |
| --- | --- | --- |
| v0.3, malla exacta de COMSOL (`mesh="externa_52_aorta.mph"`) | 4,082 MPa (+0,06 %) | 0,13 % |
| v0.3, malla propia Q1 (por defecto) | 4,14 MPa (+1,5 %) | 3,4 % |
| v0.2, apoyos sin giro, malla propia | 4,29 MPa (+5,1 %) | 4,1 % |
| v0.2, apoyos sin giro, malla de COMSOL | 4,42 MPa (+8,3 %) | 9,2 % |

La diferencia de la versión 0.2 venía de los apoyos: fijar uy en todo el segmento impide que gire y
rigidiza la viga. El resultado no depende del parámetro de penalización (10³ y 10⁴ dan lo mismo).
COMSOL deja de converger en CMOD = 0,059 mm; ArteriaFEM continúa hasta 0,146 mm con la malla de COMSOL.
La curva exportada en 2023 (`externa52_aorta_2023.txt`) corresponde a ft = 4 MPa y Gf = 123 J/m²,
valores anteriores del historial del .mph.

## Convergencia del solver

(Medida con la versión 0.2, apoyos sin giro.)

`examples/convergencia.py` corre la adventicia de aorta (ft = 0,85 MPa, Gf = 42,3 J/m²) con control por CMOD
y guarda el residuo de cada iteración de Newton (`examples/convergencia_adventicia_aorta.png`).

- Newton con tangente consistente y búsqueda lineal por retroceso; tolerancia 10⁻⁶ en el residuo relativo
  (COMSOL usa 10⁻³ por defecto).
- Los primeros 183 pasos, hasta CMOD = 0,157 mm, convergen sin respaldo en 3 a 18 iteraciones (mediana 4).
- COMSOL se detiene en CMOD = 0,059 mm; ArteriaFEM llega casi tres veces más lejos.
- En CMOD ≈ 0,157 mm la estructura entra en un retroceso brusco que el control por CMOD no puede seguir:
  el solver parte el paso, usa la tangente secante y se detiene.

## Deformación finita con Holzapfel y tejido (versión 0.4)

Módulos nuevos: `hyper.py` (material HGO), `finite.py` (`FiniteModel`), `tejido.py`
(parámetros por capa con fuente) y `problems.tissue_notched_beam`.

- Formulación Lagrangiana total; la variable por punto de integración es el gradiente de
  deformación F. Esfuerzo plano (F33 se resuelve con S33 = 0), deformación plana y axisimetría.
- Material Holzapfel-Gasser-Ogden casi incompresible, con dispersión κ y dos familias de fibras.
- Viscoelasticidad finita tipo Zener (Simo/Holzapfel) sobre la parte isocórica.
- Daño crack band en deformación finita: una variable por elemento, impulsada por la energía
  elástica; el daño empieza cuando el esfuerzo de Cauchy uniaxial llega a f_t y la energía
  disipada es G_f por unidad de área de grieta.
- La tangente se calcula por diferencias centrales del modelo constitutivo, más el término
  exacto del daño por elemento.

Verificación (`tests/test_finite.py`, 8 pruebas):

| Prueba | Resultado |
| --- | --- |
| Tracción uniaxial neo-Hooke (esfuerzo plano, def. plana, axisimetría) | error < 0,02 % |
| Tracción a lo largo de las fibras (HGO) | error 0,06 % |
| Rotación rígida de 60° (objetividad) | error 10⁻¹³ |
| Relajación viscoelástica | 1,5699 frente a 1,57 instantáneo; error < 0,01 % en t = τ |
| Energía disipada en un elemento (neo-Hooke, HGO) | 98,8 a 100 % de G_f |

- Zona cohesiva (`FiniteModel.add_cohesive`, `mesh.split_line`): ley tracción-separación
  intrínseca con la misma f_t y G_f, en la recta de la grieta frente a la muesca. Es el modelo
  de fractura para tejido: con parámetros de tejido la longitud característica
  (≈ 0,5 mm) es del tamaño de la probeta y el crack band obliga a los elementos de la banda a
  estirarse varias veces su longitud. Energía disipada en la prueba: 100,0 % (exponencial)
  y 100,1 % (lineal) de G_f.

### Resultados con tejido (nivel 3)

Misma probeta del .mph (Dn = 1,57 mm aorta, 0,78 mm coronaria, espesor Dn/8), en tracción
(SENT): extremo izquierdo fijo, mordaza derecha rígida que puede girar, control por la
apertura en la punta de la muesca (CTOD). Parámetros y fuentes en `arteriafem/tejido.py`.

```
python examples/tejido_capas.py todas      # 12 casos, unos 2 a 8 min cada uno
python examples/graficar_tejido.py         # curvas_tejido.png y resumen.csv
```

| Arteria | Capa | Dirección | f_t (kPa) | G_f (J/m²) | Pico F/A (kPa) |
| --- | --- | --- | --- | --- | --- |
| Coronaria | Íntima | circ / axial | 394 / 391 | 20,7 | 223 / 209 |
| Coronaria | Media | circ / axial | 446 / 419 | 10,3 | 135 / 246 |
| Coronaria | Adventicia | circ / axial | 1430 / 1300 | 33,2 (supuesto) | 970 / 730 |
| Aorta | Íntima | circ / axial | 394 / 391 (supuesto) | 42,3 (supuesto) | 194 / 192 |
| Aorta | Media | circ / axial | 1474 / 579 | 107 / 124,5 | 493 / 327 |
| Aorta | Adventicia | circ / axial | 3880 (supuesto en axial) | 42,3 (supuesto) | 469 / 467 (*) |

F/A es la fuerza sobre la sección Dn·Dn/8. (*) En la adventicia aórtica la fractura es muy
frágil (G_f/f_t ≈ 11 µm) y la curva da un retroceso global después del pico: solo el pico es
válido; seguir la rama descendente requiere control por longitud de arco. Las ondulaciones
de algunas curvas vienen de que los pares cohesivos se abren uno a uno (malla de Dn/31).

## Longitud de arco, viscoelasticidad y sección axisimétrica (versión 0.5)

La justificación matemática está en el documento de formulación (paso 4a).

- `FiniteModel.run_crack_front(dc0, ...)`: control indirecto por la apertura normal del primer par cohesivo que aún no se rompe. Sigue los retrocesos (la fuerza y el CMOD bajan a la vez) hasta la rotura completa. Es el que se usa para los resultados.
- `Model.run_arclength(ctod_targets, dtau0, ...)`: control por energía disipada (Gutiérrez 2004; Verhoosel et al. 2009), con cambio automático a control por apertura cuando la carga vuelve a subir.
- Ley cohesiva `law="smooth"`: t = K0·δ·exp(−δ/δp), Gf = e·ft·δp, sin quiebre en el pico, con irreversibilidad suavizada. Es la que deja converger al Newton en los retrocesos.

```
python examples/tejido_frente.py todas          # 12 casos, rotura completa
python examples/tejido_frente.py graficar       # resultados_frente/curvas_frente.png y resumen.csv
python examples/visco_tejido.py coronaria media circ 7 70 700 0
python examples/visco_tejido.py graficar        # resultados_visco/visco_velocidad.png
python examples/seccion_arteria.py              # resultados_seccion/: pared sana y placa
```

Sección axisimétrica: `artery_section(artery, plaque=False)` y `inflate(model, presiones_Pa)` en `arteriafem/problems.py`. La geometría y la placa están en `tejido.py` (`WALL_GEOMETRY`, `PLAQUE`), con sus fuentes. Usa F-bar contra el bloqueo volumétrico del Q1 y presión seguidora en la luz.

| Verificación (versión 0.5) | Resultado |
| --- | --- |
| Tubo grueso de tres capas, 10–200 mmHg, contra la solución semianalítica incompresible | 0.3 % coronaria, 0.01 % aorta |
| Tangente con F-bar y presión seguidora contra diferencias finitas | 1e-10 |
| Energía de la ley cohesiva suave | 0.99993 de Gf |
| Adventicia de la aorta con control por el frente: energía disipada al romperse | 99.2 % de Gf·área |
| Viscoelasticidad: límites rápido y lento contra los elásticos equivalentes | 129.8 vs 128.9 kPa; 143.7 → 135.7 kPa |

Resultados de los 12 casos (pico F/A en kPa, circunferencial / axial; todos se rompen por completo con 96.5–99.2 % de Gf disipado): coronaria íntima 272 / 250, media 149 / 293, adventicia 1100 / 840; aorta íntima 228 / 226, media 564 / 387, adventicia 729 / 730. Detalle en `examples/resultados_frente/resumen.csv`.

## Verificación (nivel 1)

| Prueba | Resultado |
| --- | --- |
| Patch test en tracción uniforme | error 6e-15 |
| Cilindro de Lamé axisimétrico | orden de convergencia 2,0 |
| Relajación Zener | error 4e-9 |
| Relajación Zener fraccional vs Mittag-Leffler | error 0,04 % |
| Energía disipada, ablandamiento exponencial | error 0,9 % |
| Energía disipada, ablandamiento lineal | error 0,01 % |
| Las mismas pruebas con cuadriláteros Q1 | patch 3e-15, Lamé orden 2,0, energías 0,9 % y 0,01 % |
