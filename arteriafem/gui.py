"""Interfaz grafica de ArteriaFEM (Tkinter + Matplotlib, incluidos con Python en Windows).

Ejecutar:  python -m arteriafem.gui
"""
import queue
import threading
import warnings

import numpy as np
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.tri import Triangulation

from .problems import notched_beam_model, COMSOL_CASES
from .material import Elastic, Zener, FractionalZener

BLUE, GREY = "#1f5fa8", "#888888"

CASES = {
    "Adventicia aorta (.mph)": dict(D0=3.14, E=30000.0, nu=0.49, ft=0.85, Gf=42.3),
    "Adventicia coronaria (.mph)": dict(D0=1.56, E=30000.0, nu=0.49, ft=1.5, Gf=33.2),
    "Adventicia aorta (curva exportada)": dict(D0=3.14, E=30000.0, nu=0.49, ft=4.0, Gf=123.0),
    "Tejido, Palomares fraccional": dict(D0=3.14, E=1.07, nu=0.49, ft=1.43, Gf=50.0,
                                         modelo="Zener fraccional"),
}

FIELDS = [  # (clave, etiqueta, valor inicial)
    ("D0", "D0, tamaño base (mm)", 3.14),
    ("m", "m, profundidad relativa de la muesca", 0.2),
    ("nh", "Elementos en la altura", 31),
    ("E", "E, módulo de Young (MPa)", 30000.0),
    ("nu", "ν, coeficiente de Poisson", 0.49),
    ("ft", "ft, resistencia a tracción (MPa)", 0.85),
    ("Gf", "Gf, energía de fractura (J/m²)", 42.3),
    ("Einf", "E∞, módulo de equilibrio (MPa)", 0.68),
    ("E1", "E₁, brazo de Maxwell (MPa)", 0.39),
    ("tau", "τ, tiempo de relajación (s)", 68.5),
    ("alpha", "α, orden fraccional", 0.4028),
    ("rate", "Velocidad de CMOD (mm/s)", 0.001),
    ("cmod", "CMOD máximo (mm)", 0.1),
    ("steps", "Número de pasos", 80),
]


class Stop(Exception):
    pass


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("ArteriaFEM: fractura de capas arteriales")
        self.geometry("1280x760")
        self.q = queue.Queue()
        self.stop_flag = threading.Event()
        self.worker = None
        self.result = None
        self.ref = None
        self._xs, self._ys = [], []
        self._build()
        self.after(100, self._poll)

    # ---------------------------------------------------------------- interfaz
    def _build(self):
        left = ttk.Frame(self, padding=8)
        left.pack(side=tk.LEFT, fill=tk.Y)
        ttk.Label(left, text="Caso").grid(row=0, column=0, sticky="w")
        self.case = tk.StringVar(value=list(CASES)[0])
        cb = ttk.Combobox(left, textvariable=self.case, values=list(CASES), state="readonly", width=34)
        cb.grid(row=0, column=1, pady=2)
        cb.bind("<<ComboboxSelected>>", lambda e: self._load_case())

        ttk.Label(left, text="Modelo de material").grid(row=1, column=0, sticky="w")
        self.model_kind = tk.StringVar(value="Elástico")
        ttk.Combobox(left, textvariable=self.model_kind, state="readonly", width=34,
                     values=["Elástico", "Zener", "Zener fraccional"]).grid(row=1, column=1, pady=2)
        ttk.Label(left, text="Ablandamiento").grid(row=2, column=0, sticky="w")
        self.law = tk.StringVar(value="exponencial")
        ttk.Combobox(left, textvariable=self.law, state="readonly", width=34,
                     values=["exponencial", "lineal"]).grid(row=2, column=1, pady=2)
        ttk.Label(left, text="Elemento").grid(row=3, column=0, sticky="w")
        self.element = tk.StringVar(value="Cuadrilátero Q1 (como COMSOL)")
        ttk.Combobox(left, textvariable=self.element, state="readonly", width=34,
                     values=["Cuadrilátero Q1 (como COMSOL)", "Triángulo P1"]).grid(row=3, column=1, pady=2)

        self.vars = {}
        for i, (k, lab, val) in enumerate(FIELDS, start=4):
            ttk.Label(left, text=lab).grid(row=i, column=0, sticky="w")
            v = tk.StringVar(value=str(val))
            ttk.Entry(left, textvariable=v, width=36).grid(row=i, column=1, pady=1)
            self.vars[k] = v
        r = len(FIELDS) + 4
        bf = ttk.Frame(left)
        bf.grid(row=r, column=0, columnspan=2, pady=10, sticky="we")
        self.btn_run = ttk.Button(bf, text="Calcular", command=self.run)
        self.btn_run.pack(side=tk.LEFT, padx=2)
        ttk.Button(bf, text="Detener", command=self.stop_flag.set).pack(side=tk.LEFT, padx=2)
        ttk.Button(bf, text="Cargar curva COMSOL", command=self.load_ref).pack(side=tk.LEFT, padx=2)
        bf2 = ttk.Frame(left)
        bf2.grid(row=r + 1, column=0, columnspan=2, sticky="we")
        ttk.Button(bf2, text="Exportar CSV", command=self.export_csv).pack(side=tk.LEFT, padx=2)
        ttk.Button(bf2, text="Guardar figura", command=self.save_fig).pack(side=tk.LEFT, padx=2)
        self.progress = ttk.Progressbar(left, length=320)
        self.progress.grid(row=r + 2, column=0, columnspan=2, pady=8)
        self.status = tk.StringVar(value="Listo.")
        ttk.Label(left, textvariable=self.status, wraplength=330).grid(row=r + 3, column=0, columnspan=2,
                                                                       sticky="w")

        right = ttk.Frame(self)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        self.fig = Figure(figsize=(8, 7), dpi=100)
        self.ax1 = self.fig.add_subplot(2, 1, 1)
        self.ax2 = self.fig.add_subplot(2, 1, 2)
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        NavigationToolbar2Tk(self.canvas, right)
        self._style_axes()
        self.canvas.draw()

    def _style_axes(self):
        self.ax1.set_xlabel("CMOD (mm)")
        self.ax1.set_ylabel("Carga / loadSurf² (MPa)")
        self.ax1.spines[["top", "right"]].set_visible(False)
        self.ax2.set_aspect("equal")
        self.ax2.set_xlabel("x (mm)")
        self.ax2.set_ylabel("y (mm)")
        self.ax2.set_title("Daño d")

    def _load_case(self):
        c = CASES[self.case.get()]
        for k in ("D0", "E", "nu", "ft", "Gf"):
            self.vars[k].set(str(c[k]))
        self.model_kind.set(c.get("modelo", "Elástico"))

    # ---------------------------------------------------------------- calculo
    def _params(self):
        p = {k: float(v.get()) for k, v in self.vars.items()}
        p["nh"] = int(float(p["nh"]))
        p["steps"] = int(float(p["steps"]))
        return p

    def run(self):
        if self.worker and self.worker.is_alive():
            return
        try:
            p = self._params()
        except ValueError:
            messagebox.showerror("ArteriaFEM", "Hay un valor que no es un número.")
            return
        kind = self.model_kind.get()
        if kind == "Elástico":
            visco = Elastic(p["E"] * 1e6)
        elif kind == "Zener":
            visco = Zener(p["Einf"] * 1e6, p["E1"] * 1e6, p["tau"])
        else:
            visco = FractionalZener(p["Einf"] * 1e6, p["E1"] * 1e6, p["tau"], p["alpha"])
        law = "exponential" if self.law.get() == "exponencial" else "linear"
        self.stop_flag.clear()
        self._xs, self._ys = [], []
        self.btn_run.state(["disabled"])
        self.progress["maximum"] = p["steps"]
        self.progress["value"] = 0
        self.status.set("Calculando...")
        p["element"] = "quad" if self.element.get().startswith("Cuadr") else "tri"
        self.worker = threading.Thread(target=self._work, args=(p, visco, law), daemon=True)
        self.worker.start()

    def _work(self, p, visco, law):
        try:
            with warnings.catch_warnings(record=True) as wlist:
                warnings.simplefilter("always")
                model = notched_beam_model(D0=p["D0"] * 1e-3, E=p["E"] * 1e6, nu=p["nu"],
                                           ft=p["ft"] * 1e6, Gf=p["Gf"], m=p["m"], law=law,
                                           visco=visco, elems_per_height=p["nh"],
                                           element=p["element"])
                for w in wlist:
                    self.q.put(("msg", str(w.message)))
            cm = np.linspace(0, p["cmod"], p["steps"] + 1)[1:] * 1e-3
            dt = (cm[1] - cm[0]) / (p["rate"] * 1e-3) if len(cm) > 1 else 1.0
            ls = model.params["load_width"]

            def cb(mdl):
                if self.stop_flag.is_set():
                    raise Stop()
                h = mdl.history[-1]
                self.q.put(("step", len(mdl.history), h.cmod * 1e3, h.force / (ls * mdl.t) / 1e6))

            model.run(cm, dts=dt, control="cmod", callback=cb)
            self.q.put(("done", model, "Cálculo terminado."))
        except Stop:
            self.q.put(("done", model, "Cálculo detenido."))
        except Exception as e:  # el error se muestra en la interfaz
            self.q.put(("error", str(e), locals().get("model")))

    def _poll(self):
        updated = False
        try:
            while True:
                item = self.q.get_nowait()
                if item[0] == "step":
                    _, n, x, y = item
                    self._xs.append(x)
                    self._ys.append(y)
                    self.progress["value"] = n
                    updated = True
                elif item[0] == "msg":
                    self.status.set("Aviso: " + item[1])
                elif item[0] in ("done", "error"):
                    model = item[1] if item[0] == "done" else item[2]
                    self.result = model
                    self.btn_run.state(["!disabled"])
                    self.status.set(item[2] if item[0] == "done" else "Error: " + item[1])
                    if model is not None and model.history:
                        self._draw_damage(model)
                    updated = True
        except queue.Empty:
            pass
        if updated:
            self._draw_curve()
        self.after(150, self._poll)

    # ---------------------------------------------------------------- graficas
    def _draw_curve(self):
        self.ax1.clear()
        if self.ref is not None:
            self.ax1.plot(self.ref[:, 0], self.ref[:, 1] / 1e6, color=GREY, lw=2.5, label="COMSOL")
        self.ax1.plot(self._xs, self._ys, color=BLUE, lw=2, label="ArteriaFEM")
        self.ax1.legend(frameon=False)
        self._style_axes()
        self.canvas.draw_idle()

    def _draw_damage(self, model):
        self.ax2.clear()
        mesh = model.mesh
        t, owner = mesh.triangles()
        tri = Triangulation(mesh.nodes[:, 0] * 1e3, mesh.nodes[:, 1] * 1e3, t)
        d = model.d.reshape(mesh.n_elems, -1).max(1)[owner]
        pc = self.ax2.tripcolor(tri, facecolors=d, cmap="Blues", vmin=0, vmax=1, edgecolors="none")
        if not hasattr(self, "_cbar"):
            self._cbar = self.fig.colorbar(pc, ax=self.ax2, shrink=0.8)
        else:
            self._cbar.update_normal(pc)
        self._style_axes()
        self.canvas.draw_idle()

    # ---------------------------------------------------------------- archivos
    def load_ref(self):
        f = filedialog.askopenfilename(title="Curva exportada de COMSOL",
                                       filetypes=[("Texto", "*.txt *.csv"), ("Todos", "*.*")])
        if f:
            try:
                self.ref = np.loadtxt(f, comments="%", delimiter=None)
            except ValueError:
                self.ref = np.loadtxt(f, comments="%", delimiter=",", skiprows=1)
            self._draw_curve()

    def export_csv(self):
        if not self._xs:
            return
        f = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")])
        if f:
            np.savetxt(f, np.column_stack([self._xs, self._ys]), delimiter=",",
                       header="CMOD_mm,carga_sobre_loadSurf2_MPa", comments="")

    def save_fig(self):
        f = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG", "*.png")])
        if f:
            self.fig.savefig(f, dpi=150)


def main():
    App().mainloop()


if __name__ == "__main__":
    main()
