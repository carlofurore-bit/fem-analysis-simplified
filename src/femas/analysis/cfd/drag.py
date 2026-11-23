"""Drag estimate.

Inviscid potential flow has zero net drag (d'Alembert's paradox), so we add
a separate empirical estimate based on frontal area × Cd:

    D = ½ ρ U² · A_frontal · Cd

`A_frontal` is computed from the meshed surface by projecting all panels onto
the plane normal to the free-stream and summing the *positive-facing*
projected areas (panels whose outward normal has a positive dot product with
the flow direction). This catches the "windward" side of the body.

`Cd` is user-supplied (typical values for common shapes are in
`physics/fluids.py::SHAPE_CD`). When no Cd is given, we default to 0.7 — a
conservative value for arbitrary blunt geometry.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class DragEstimate:
    drag_force_n: float
    frontal_area_m2: float
    Cd_used: float
    reynolds: float | None = None      # optional, computed when viscosity > 0


def frontal_area(centroids, normals, areas, flow_direction) -> float:
    """Sum of |projected area| for panels whose outward normal points (at
    least partially) into the flow."""
    flow = np.asarray(flow_direction, dtype=np.float64)
    flow /= max(float(np.linalg.norm(flow)), 1e-12)
    n_dot_f = normals @ flow
    windward = n_dot_f > 0
    if not np.any(windward):
        return 0.0
    return float(np.sum(areas[windward] * n_dot_f[windward]))


def estimate_drag(
    centroids, normals, areas, free_stream, density, Cd: float, viscosity: float | None = None,
    bbox_diag: float | None = None,
) -> DragEstimate:
    """Compute the drag estimate plus the Reynolds number for reference."""
    U = np.asarray(free_stream, dtype=np.float64)
    U_mag = float(np.linalg.norm(U))
    if U_mag == 0:
        return DragEstimate(drag_force_n=0.0, frontal_area_m2=0.0, Cd_used=Cd)
    A_f = frontal_area(centroids, normals, areas, U)
    D = 0.5 * float(density) * U_mag ** 2 * A_f * float(Cd)
    Re = None
    if viscosity is not None and viscosity > 0 and bbox_diag is not None:
        Re = density * U_mag * bbox_diag / viscosity
    return DragEstimate(
        drag_force_n=D,
        frontal_area_m2=A_f,
        Cd_used=float(Cd),
        reynolds=Re,
    )
