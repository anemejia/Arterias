"""ArteriaFEM: solver de elementos finitos para fractura de capas arteriales.

Formulacion: ver el documento "Formulacion matematica del modelo de fractura arterial".
Elementos triangulares lineales (P1), igual que la discretizacion "Linear" del modelo COMSOL.
"""
from .mesh import Mesh, notched_beam_mesh, rectangle_mesh
from .material import Material, Elastic, Zener, FractionalZener, Damage
from .fem import Model, StepResult
from .hyper import HGO, FiniteMaterial
from .finite import FiniteModel

__version__ = "0.5.0"
