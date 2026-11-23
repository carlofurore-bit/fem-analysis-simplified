"""SolverBackend protocol and result container.

A backend takes an analysis model (mesh + material + BCs + analysis kind) and
returns a result (displacement, stress, etc.). v1 ships CalculiX; an in-process
SfePy backend will plug in here for v2's topology-optimization inner loop.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np


@dataclass
class StaticResult:
    """Linear-static result fields, all on nodes."""

    displacement: np.ndarray             # (N, 3) m
    von_mises_nodal: np.ndarray          # (N,) Pa
    stress_tensor_nodal: np.ndarray | None = None   # (N, 6) Pa, Voigt order: σxx, σyy, σzz, σxy, σyz, σxz
    principal_stress: np.ndarray | None = None      # (N, 3) Pa
    reaction_forces: dict[str, np.ndarray] = field(default_factory=dict)  # bc_name -> (3,)


@dataclass
class ModalResult:
    """Eigenfrequency analysis output: a stack of frequencies and matched mode shapes."""

    frequencies_hz: np.ndarray           # (n_modes,)
    mode_shapes: np.ndarray              # (n_modes, n_nodes, 3) — unit-normalized displacements


@dataclass
class HarmonicResult:
    """Steady-state-dynamics output: complex displacement amplitudes vs. frequency."""

    frequencies_hz: np.ndarray           # (n_freq,)
    displacement_complex: np.ndarray     # (n_freq, n_nodes, 3) complex128


@dataclass
class StaticAnalysis:
    """Concrete inputs to a static solve. Mesh+material+BCs assembled by the orchestrator."""

    mesh: "object"                       # MeshData (avoid import cycle)
    material: "object"                   # IsotropicMaterial
    boundary_conditions: list            # list of BoundaryCondition subclasses
    name: str = "static"


class SolverBackend(Protocol):
    """Protocol every solver implementation must satisfy."""

    def solve_linear_static(self, analysis: StaticAnalysis) -> StaticResult:
        ...
