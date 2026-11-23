"""Tet mesh data container.

All coordinates in metres. Element connectivity is 0-indexed into `nodes`.
Element ordering follows gmsh convention; the CalculiX writer (Phase 1) is
responsible for the gmsh→Abaqus C3D10 reorder.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class MeshData:
    nodes: np.ndarray                                 # (N, 3) float64, in metres
    elements: np.ndarray                              # (M, k) int32, 0-indexed; k=4 (TET4) or 10 (TET10)
    element_order: int = 2                            # 1 = TET4, 2 = TET10
    # Per-face surface elements (triangles), keyed by the OCC face index from BRep.faces().
    # Connectivity arrays are 0-indexed into `nodes`. Triangle order matches element_order:
    # k_surf = 3 (TRI3) for order=1, k_surf = 6 (TRI6) for order=2.
    surface_groups: dict[int, np.ndarray] = field(default_factory=dict)

    @property
    def num_nodes(self) -> int:
        return self.nodes.shape[0]

    @property
    def num_elements(self) -> int:
        return self.elements.shape[0]

    def bounding_box(self) -> tuple[np.ndarray, np.ndarray]:
        return self.nodes.min(axis=0), self.nodes.max(axis=0)
