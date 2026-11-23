"""Dynamics-related boundary conditions.

For v1.5 this houses **steady rotation** (centrifugal body load) and **harmonic
forced excitation** (used by the modal-based steady-state-dynamics analysis in
Phase D). Both inherit from ``BoundaryCondition`` so they live in the project's
boundary-conditions dict alongside fixed supports and pressure loads.

Coordinates are SI:
- ``axis_origin_m``  — point on the rotation/excitation axis, metres
- ``axis_direction`` — unit vector defining the axis
- ``omega_rad_s``    — angular velocity in radians per second (use rpm × π/30)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

from femas.physics.boundary import BCKind, BoundaryCondition


@dataclass
class RotationLoad(BoundaryCondition):
    """Steady centrifugal body load due to spinning about a fixed axis.

    Applied to the entire body element set; the local centrifugal force per
    unit volume is ``ρ ω² r`` (r = distance from the axis to the point).
    CalculiX implements this via ``*DLOAD`` with ``TYPE=CENTRIF``.
    """

    kind: BCKind = "rotation"   # type: ignore[assignment]   # extends the BCKind union loosely
    axis_origin_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    axis_direction: tuple[float, float, float] = (0.0, 0.0, 1.0)
    omega_rad_s: float = 0.0

    @staticmethod
    def rpm_to_rad_s(rpm: float) -> float:
        return rpm * math.pi / 30.0

    @staticmethod
    def rad_s_to_rpm(rad_s: float) -> float:
        return rad_s * 30.0 / math.pi


@dataclass
class GravityLoad(BoundaryCondition):
    """Gravitational body load applied to the entire volume.

    CalculiX implements this via `*DLOAD` with `TYPE=GRAV` — every element's
    contribution is automatically `ρ · g · direction` integrated over its
    volume. No need for the user to compute mass explicitly; the material
    density on the *SOLID SECTION provides ρ.
    """

    kind: BCKind = "gravity"   # type: ignore[assignment]
    direction: tuple[float, float, float] = (0.0, 0.0, -1.0)   # unit vector
    magnitude_m_s2: float = 9.81


@dataclass
class HarmonicForce(BoundaryCondition):
    """Harmonic point/face force used as excitation for steady-state dynamics.

    The force amplitude is the peak value; CalculiX evaluates the response at
    the swept frequencies defined on the LoadCase (f_start, f_end, n_points).
    """

    kind: BCKind = "harmonic_force"   # type: ignore[assignment]
    fx: float = 0.0
    fy: float = 0.0
    fz: float = 0.0
    target_mode: Literal["face", "point"] = "point"

    def magnitude(self) -> float:
        return (self.fx ** 2 + self.fy ** 2 + self.fz ** 2) ** 0.5


def auto_pin_nodes_for_rotation(
    nodes_xyz,
    axis_origin_m: tuple[float, float, float],
    axis_direction: tuple[float, float, float],
    *,
    max_pins: int = 60,
    radius_cap_fraction: float = 0.10,
) -> tuple[list[int], float]:
    """Pin all mesh nodes inside a thin cylindrical "shaft" around the
    rotation axis. The pinned set runs the FULL LENGTH of the axis through
    the body, not just a clump at one end — so the entire axis line stays
    fixed in space while the body deforms radially outward under centrifugal
    pull.

    Physics:
    - Centrifugal body force per unit volume is ``ρ ω² r``. At r = 0 (on the
      axis) the force vanishes; very near r = 0 the force is small. So
      pinning a thin axial tube of nodes is essentially zero-energy work
      and does not bias the radial stress distribution (this is exactly
      the standard analytical model: a shaft holding a spinning disk).
    - Spanning the FULL AXIAL EXTENT of the body matters: if we pinned only
      a small hub at one end of the axis, the opposite end of the axis line
      would still be free to wander sideways under the integrated lateral
      moment, and the deformation would look like a tilted / diagonally
      stretched body. Pinning along the whole length kills this mode.

    Strategy:
    1. Compute each node's radial distance r and signed axial coordinate t.
    2. Grow the pin radius from 0.5% to ``radius_cap_fraction × bbox_diag``
       until the selected set has BOTH enough nodes AND spans at least 50%
       of the body's projected axial extent.
    3. Down-sample the result with a stride based on axial coordinate so
       we don't bias toward the dense end of a tet mesh.

    Returns ``(node_ids, r_pin)``. Caller should drop the resulting
    DisplacementConstraint into the project with all 3 translation DOFs
    locked.
    """
    import numpy as _np

    nodes = _np.asarray(nodes_xyz, dtype=_np.float64)
    if nodes.shape[0] == 0:
        return [], 0.0
    o = _np.asarray(axis_origin_m, dtype=_np.float64)
    d = _np.asarray(axis_direction, dtype=_np.float64)
    d_norm = float(_np.linalg.norm(d))
    if d_norm < 1e-12:
        return [], 0.0
    d /= d_norm

    rel = nodes - o
    axial = rel @ d                                   # (N,) signed along-axis
    perp = rel - axial[:, None] * d[None, :]
    r_dist = _np.linalg.norm(perp, axis=1)            # (N,) radial dist

    bbox = nodes.max(axis=0) - nodes.min(axis=0)
    diag = float(_np.linalg.norm(bbox))
    r_cap = diag * float(radius_cap_fraction)

    # Reference axial extent: the body's projection onto the axis
    body_axial_extent = float(axial.max() - axial.min())
    # Want the pinned cluster to span at least half of that
    target_axial_span = max(body_axial_extent * 0.5, 1e-9)

    # Grow r_pin until we have nodes spanning enough axial extent
    r_pin = max(diag * 0.005, 1e-9)
    selected_ids: list[int] = []
    while r_pin <= r_cap:
        mask = r_dist < r_pin
        if mask.sum() >= 6:
            sel_axial = axial[mask]
            span = float(sel_axial.max() - sel_axial.min())
            if span >= target_axial_span:
                selected_ids = _np.where(mask)[0].tolist()
                break
        r_pin *= 1.4

    if not selected_ids:
        # Fallback: use whatever radius gave us SOMETHING
        mask = r_dist < r_cap
        if mask.sum() >= 3:
            selected_ids = _np.where(mask)[0].tolist()
            r_pin = r_cap
        else:
            # Take the 6 closest regardless
            closest = _np.argsort(r_dist)[:6].tolist()
            return closest, float(r_dist[closest[-1]] if closest else 0.0)

    # Down-sample if too many: stratified along axial direction so the pinned
    # set is distributed evenly along the body's axis (not bunched).
    if len(selected_ids) > max_pins:
        sel_arr = _np.asarray(selected_ids)
        order = _np.argsort(axial[sel_arr])
        # Pick max_pins evenly-spaced indices
        idxs = _np.linspace(0, len(sel_arr) - 1, max_pins).round().astype(int)
        sel_arr = sel_arr[order][idxs]
        selected_ids = _np.unique(sel_arr).tolist()

    return selected_ids, float(r_pin)


@dataclass
class VibrationSetup:
    """Pure-data record of a linear-oscillation setup for vibration preview.

    Geometry:
    - ``axis_origin_m`` + ``axis_direction``: the axis-of-symmetry the user
      picked (typically a cylindrical face).
    - ``face_normal``: the outward normal of the user-picked face whose plane
      the oscillation should lie parallel to.

    The projection-line direction is the unique unit vector perpendicular to
    ``axis_direction`` AND parallel to the picked face's plane:
        ``projection = normalize(axis × face_normal)``
    This is symmetric (a clean sinusoid, not an ellipse) when the picked face
    is non-orthogonal to the axis.

    Amplitude is the peak displacement in metres; frequency in Hz.
    """

    axis_origin_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    axis_direction: tuple[float, float, float] = (0.0, 0.0, 1.0)
    face_normal: tuple[float, float, float] = (1.0, 0.0, 0.0)
    amplitude_m: float = 1e-3
    frequency_hz: float = 50.0

    def projection_direction(self) -> tuple[float, float, float]:
        """Return ``normalize(axis × face_normal)``. Falls back to (1, 0, 0)
        if the cross product is degenerate (face normal parallel to axis)."""
        import math as _m

        ax, ay, az = self.axis_direction
        nx, ny, nz = self.face_normal
        cx = ay * nz - az * ny
        cy = az * nx - ax * nz
        cz = ax * ny - ay * nx
        norm = _m.sqrt(cx * cx + cy * cy + cz * cz)
        if norm < 1e-9:
            return (1.0, 0.0, 0.0)
        return (cx / norm, cy / norm, cz / norm)
