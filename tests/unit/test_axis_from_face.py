"""BRep.axis_from_face — verify on programmatic analytic surfaces."""

from __future__ import annotations

import pytest

pytest.importorskip("OCP", reason="cadquery-ocp not installed")

import math

import numpy as np

from femas.cad.brep import BRep


def _box(size_mm: float = 10.0) -> BRep:
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.gp import gp_Pnt
    return BRep(
        BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0), size_mm, size_mm, size_mm).Shape(),
        unit_to_m=1e-3,
    )


def _cylinder(radius_mm=10.0, height_mm=20.0) -> BRep:
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    axis = gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1))
    return BRep(
        BRepPrimAPI_MakeCylinder(axis, radius_mm, height_mm).Shape(),
        unit_to_m=1e-3,
    )


def _sphere(radius_mm=15.0) -> BRep:
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeSphere
    from OCP.gp import gp_Pnt
    return BRep(
        BRepPrimAPI_MakeSphere(gp_Pnt(5, 5, 5), radius_mm).Shape(),
        unit_to_m=1e-3,
    )


def test_cylinder_face_axis_exact():
    """For a cylinder, OCP's `Cylinder()` exposes the exact axis. We should
    return that axis, NOT a curvature fit."""
    brep = _cylinder(radius_mm=10.0, height_mm=20.0)
    # Find the cylindrical face (largest area, normal in xy)
    cyl_face_idx = None
    for f in brep.faces():
        nx, ny, nz = f.avg_normal
        if abs(nz) < 0.5 and f.area > 5e-4:   # >500 mm² and not horizontal
            cyl_face_idx = f.index
            break
    assert cyl_face_idx is not None

    origin, direction, radius, kind = brep.axis_from_face(cyl_face_idx)
    assert kind == "cylinder"
    # Axis origin: (0,0,0) in metres. (Cylinder axis passes through origin)
    assert origin == pytest.approx((0.0, 0.0, 0.0), abs=1e-9)
    # Axis direction: +z
    assert direction == pytest.approx((0.0, 0.0, 1.0), abs=1e-9)
    # Radius: 10 mm
    assert radius == pytest.approx(0.010, rel=1e-9)


def test_planar_face_raises():
    """Picking a flat box face must raise — there's no canonical rotation axis."""
    brep = _box(10.0)
    # Pick any face (all are flat)
    f0 = brep.faces()[0]
    with pytest.raises(ValueError, match="planar"):
        brep.axis_from_face(f0.index)


def test_sphere_face_returns_sphere_kind():
    """Sphere has no unique axis, but OCP gives one via the local frame."""
    brep = _sphere(radius_mm=15.0)
    f0 = brep.faces()[0]
    origin, direction, radius, kind = brep.axis_from_face(f0.index)
    assert kind == "sphere"
    # Origin = sphere centre (5, 5, 5) mm
    assert origin == pytest.approx((0.005, 0.005, 0.005), abs=1e-9)
    # Direction is a unit vector
    assert math.isclose(np.linalg.norm(direction), 1.0, abs_tol=1e-9)
    assert radius == pytest.approx(0.015, rel=1e-9)
