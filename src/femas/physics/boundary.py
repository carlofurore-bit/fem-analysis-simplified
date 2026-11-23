"""Boundary-condition data model.

All quantities SI: forces in newtons, pressures in pascals, displacements in metres.

Each BC carries:
- `face_ids`: the OCC face indices it targets (always populated)
- `target_mode`: how the BC applies on that face — `"face"` distributes across
  all face nodes (uniform); `"point"` applies at a single mesh node, the one
  stored in `target_node_ids[0]`. The user picks a point in 3D and we snap
  to the nearest node.

DOF-selective constraint (`DisplacementConstraint`) replaces the v1
`FixedSupport`/`PrescribedDisplacement` pair. Each translation DOF (Ux/Uy/Uz)
can be independently locked at a value (default 0). The all-three-locked case
is the "fixed support" preset; one-DOF locks are rollers / symmetry planes.

`FixedSupport` and `PrescribedDisplacement` remain importable as backwards-
compatibility aliases that synthesize a `DisplacementConstraint` so old call
sites and test fixtures still work; persistence translates the legacy disk
formats on load (see `core/persistence.py`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal
from uuid import uuid4


def _new_id() -> str:
    return uuid4().hex[:12]


BCKind = Literal[
    "displacement",          # generalized DOF constraint (was: "fixed", "prescribed_displacement")
    "force",
    "pressure",
    # legacy strings still parsed by persistence — never emitted by new code
    "fixed",
    "prescribed_displacement",
]


TargetMode = Literal["face", "point"]


@dataclass
class BoundaryCondition:
    """Common base for all BCs.

    `face_ids` is the list of OCC face indices the BC sits on (the BRep faces
    the user picked). Even point-mode BCs keep this populated so the UI knows
    which face to highlight when the BC is selected; the actual mesh node used
    by the solver is in `target_node_ids` when `target_mode == "point"`.
    """

    id: str = field(default_factory=_new_id)
    name: str = ""
    kind: BCKind = "displacement"
    part_id: str = ""
    face_ids: list[int] = field(default_factory=list)
    target_mode: TargetMode = "face"
    # 0-based node ids in the mesh; only meaningful when target_mode == "point"
    target_node_ids: list[int] = field(default_factory=list)


@dataclass
class DisplacementConstraint(BoundaryCondition):
    """Per-DOF displacement constraint with optional rotation locks.

    Translation DOFs (Ux/Uy/Uz) and rotation DOFs (Rx/Ry/Rz) are independently
    locked at optional values (defaults 0 — translations in metres, rotations
    in radians). The "fixed support" preset locks all three translations.

    Solid TET10 nodes natively have only translation DOFs. To make a rotation
    lock physically meaningful, the solver writer emits a CalculiX `*RIGID BODY`
    MPC connecting the constrained face's nodes to a reference node. The
    reference node then has all 6 DOFs available (1-3 translation, 4-6
    rotation about its own coordinates) — locking those propagates rigidly to
    the whole region. This is the "incastro" pattern: pinning all 6 DOFs at one
    point removes all rigid-body modes for the connected region.
    """

    kind: BCKind = "displacement"
    fix_ux: bool = False
    fix_uy: bool = False
    fix_uz: bool = False
    ux_value: float = 0.0    # m
    uy_value: float = 0.0    # m
    uz_value: float = 0.0    # m
    # Rotation locks (only meaningful with a *RIGID BODY MPC — the inp writer
    # generates the MPC automatically when any of these is True).
    fix_rx: bool = False
    fix_ry: bool = False
    fix_rz: bool = False
    rx_value: float = 0.0    # rad
    ry_value: float = 0.0    # rad
    rz_value: float = 0.0    # rad

    @property
    def has_rotation_lock(self) -> bool:
        return self.fix_rx or self.fix_ry or self.fix_rz

    @property
    def total_locked_dofs(self) -> int:
        return (
            int(self.fix_ux) + int(self.fix_uy) + int(self.fix_uz)
            + int(self.fix_rx) + int(self.fix_ry) + int(self.fix_rz)
        )

    @classmethod
    def fixed_support(
        cls,
        *,
        name: str = "",
        part_id: str = "",
        face_ids: list[int] | None = None,
        target_mode: TargetMode = "face",
        target_node_ids: list[int] | None = None,
    ) -> "DisplacementConstraint":
        """Convenience preset: lock all three translation DOFs at zero."""
        return cls(
            name=name or "Fixed support",
            part_id=part_id,
            face_ids=face_ids or [],
            target_mode=target_mode,
            target_node_ids=target_node_ids or [],
            fix_ux=True,
            fix_uy=True,
            fix_uz=True,
        )

    @classmethod
    def incastro_6dof(
        cls,
        *,
        name: str = "",
        part_id: str = "",
        face_ids: list[int] | None = None,
        target_node_ids: list[int] | None = None,
    ) -> "DisplacementConstraint":
        """Preset: lock all 6 DOFs (3 translation + 3 rotation) — full clamp.

        Two routes depending on whether a specific point was picked:
        - ``target_node_ids`` given → POINT-mode incastro: the solver writer
          emits a `*RIGID BODY` MPC that couples the face's nodes to a
          synthetic reference at the picked point and locks 6 DOFs there.
        - ``target_node_ids`` empty → FACE-mode incastro: just lock all 3
          translation DOFs on every face node. For a planar face that's
          mathematically equivalent to a 6-DOF clamp (the face cannot
          translate or rotate as a rigid body) and avoids the empirically
          fragile MPC composition.
        """
        return cls(
            name=name or "Incastro (6-DOF)",
            part_id=part_id,
            face_ids=face_ids or [],
            target_mode="point" if target_node_ids else "face",
            target_node_ids=target_node_ids or [],
            fix_ux=True, fix_uy=True, fix_uz=True,
            # Rotation flags only useful in point-mode (where the MPC creates
            # rotation DOFs at the reference). For face-mode they're ignored
            # by the writer; we still set them so editing keeps the user's
            # intent visible in the dialog.
            fix_rx=True, fix_ry=True, fix_rz=True,
        )


@dataclass
class ForceLoad(BoundaryCondition):
    """Total force vector applied to the target.

    `target_mode`:
        - "face":  total |F| distributed over the face(s). The split among
                   nodes follows `lumping_mode` (see below).
        - "point": entire force concentrated at the mesh node in
                   `target_node_ids[0]` — the one closest to the user-picked
                   point on the face.

    `lumping_mode` (face mode only):
        - "consistent": energy-equivalent shape-function integration. For a
          TRI6 surface element of area A under constant traction t = F/A,
          the consistent nodal forces (∫ N_i dA · t) put 0 on each corner
          and (A/3)·t on each midpoint. This is the standard analytical
          treatment (Bathe, *FEP* §4.2.2) and gives the correct stress at
          the load point in the limit. **Default in v1.7+.**
        - "equal_share": legacy v1–v1.6 behaviour, F/N to each face node.
          Available for bit-for-bit reproduction of older saved cases.
    """

    kind: BCKind = "force"
    fx: float = 0.0
    fy: float = 0.0
    fz: float = 0.0
    # Legacy field name from v1; persistence keeps it in sync with target_mode
    apply_as: str = "uniform"
    lumping_mode: str = "consistent"   # "consistent" | "equal_share"

    def magnitude(self) -> float:
        return (self.fx**2 + self.fy**2 + self.fz**2) ** 0.5

    def __post_init__(self) -> None:
        # Reconcile the legacy `apply_as` with `target_mode` so old code paths
        # that still set apply_as keep working.
        if self.apply_as == "point" and self.target_mode != "point":
            self.target_mode = "point"
        elif self.apply_as == "uniform" and self.target_mode == "point":
            self.apply_as = "point"
        elif self.target_mode == "face":
            self.apply_as = "uniform"


@dataclass
class PressureLoad(BoundaryCondition):
    """Uniform pressure normal to the face(s). Positive = inward (compressive).

    Pressure is intrinsically distributed and ignores `target_mode`.
    """

    kind: BCKind = "pressure"
    pressure: float = 0.0   # Pa


# --------------------------------------------------------------------------
# Backwards compatibility shims
# --------------------------------------------------------------------------

def FixedSupport(  # noqa: N802 — historical name
    *,
    id: str | None = None,
    name: str = "",
    part_id: str = "",
    face_ids: list[int] | None = None,
    kind: str = "fixed",
    target_mode: TargetMode = "face",
    target_node_ids: list[int] | None = None,
) -> DisplacementConstraint:
    """Backwards-compatible factory. Returns a fully-locked DisplacementConstraint."""
    bc = DisplacementConstraint.fixed_support(
        name=name,
        part_id=part_id,
        face_ids=face_ids or [],
        target_mode=target_mode,
        target_node_ids=target_node_ids or [],
    )
    if id is not None:
        bc.id = id
    return bc


def PrescribedDisplacement(  # noqa: N802 — historical name
    *,
    id: str | None = None,
    name: str = "",
    part_id: str = "",
    face_ids: list[int] | None = None,
    kind: str = "prescribed_displacement",
    target_mode: TargetMode = "face",
    target_node_ids: list[int] | None = None,
    ux: float | None = None,
    uy: float | None = None,
    uz: float | None = None,
) -> DisplacementConstraint:
    """Backwards-compatible factory. Maps `ux=0.0` → fix Ux at 0, `ux=None` → free."""
    bc = DisplacementConstraint(
        name=name,
        part_id=part_id,
        face_ids=face_ids or [],
        target_mode=target_mode,
        target_node_ids=target_node_ids or [],
        fix_ux=(ux is not None),
        fix_uy=(uy is not None),
        fix_uz=(uz is not None),
        ux_value=ux if ux is not None else 0.0,
        uy_value=uy if uy is not None else 0.0,
        uz_value=uz if uz is not None else 0.0,
    )
    if id is not None:
        bc.id = id
    return bc
