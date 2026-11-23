"""BC dataclasses and persistence round-trip."""

from pathlib import Path

import pytest

from femas.core.persistence import load, save
from femas.core.project import Project
from femas.materials.library import MaterialLibrary
from femas.physics.boundary import (
    DisplacementConstraint,
    FixedSupport,
    ForceLoad,
    PrescribedDisplacement,
    PressureLoad,
)


def test_force_load_magnitude():
    f = ForceLoad(fx=3.0, fy=4.0, fz=0.0)
    assert f.magnitude() == pytest.approx(5.0)


def test_fixed_support_factory_locks_all_three_dofs():
    """The legacy FixedSupport factory returns a fully-locked DisplacementConstraint."""
    bc = FixedSupport(name="fix", part_id="p", face_ids=[0])
    assert isinstance(bc, DisplacementConstraint)
    assert bc.fix_ux and bc.fix_uy and bc.fix_uz
    assert bc.ux_value == 0.0 and bc.uy_value == 0.0 and bc.uz_value == 0.0
    assert bc.kind == "displacement"


def test_prescribed_displacement_factory_translates_per_dof():
    """ux=0.001 → fix Ux at 0.001 m; uy=None → free."""
    bc = PrescribedDisplacement(name="d", part_id="p", face_ids=[0], ux=0.001, uy=None, uz=None)
    assert isinstance(bc, DisplacementConstraint)
    assert bc.fix_ux and bc.ux_value == pytest.approx(0.001)
    assert not bc.fix_uy and not bc.fix_uz


def test_round_trip_preserves_bc_classes(tmp_path: Path):
    proj = Project(name="bc-round-trip")
    bc1 = FixedSupport(name="fix1", part_id="p", face_ids=[0, 1])
    bc2 = ForceLoad(name="f1", part_id="p", face_ids=[2], fx=10.0, fy=0.0, fz=-200.0)
    bc3 = PressureLoad(name="p1", part_id="p", face_ids=[3], pressure=1.5e6)
    bc4 = PrescribedDisplacement(name="d1", part_id="p", face_ids=[4], ux=0.001, uy=None, uz=None)
    for bc in (bc1, bc2, bc3, bc4):
        proj.boundary_conditions[bc.id] = bc

    out = tmp_path / "bc.femas"
    save(proj, out)
    loaded = load(out)

    by_name = {bc.name: bc for bc in loaded.boundary_conditions.values()}
    assert isinstance(by_name["fix1"], DisplacementConstraint)
    assert isinstance(by_name["f1"], ForceLoad)
    assert isinstance(by_name["p1"], PressureLoad)
    assert isinstance(by_name["d1"], DisplacementConstraint)
    assert by_name["fix1"].face_ids == [0, 1]
    assert by_name["fix1"].fix_ux and by_name["fix1"].fix_uy and by_name["fix1"].fix_uz
    assert by_name["f1"].fz == pytest.approx(-200.0)
    assert by_name["p1"].pressure == pytest.approx(1.5e6)
    assert by_name["d1"].fix_ux and by_name["d1"].ux_value == pytest.approx(0.001)
    assert not by_name["d1"].fix_uy and not by_name["d1"].fix_uz


def test_legacy_v1_save_format_loads_as_displacement_constraint(tmp_path: Path):
    """A `.femas` saved by v1 contains kind='fixed' BCs. v1.5 loader must
    transparently promote them to DisplacementConstraint without crashing."""
    import json
    import zipfile

    legacy_manifest = {
        "version": 1,
        "name": "legacy",
        "parts": {},
        "materials": {},
        "boundary_conditions": {
            "abc123": {
                "id": "abc123",
                "name": "old-fix",
                "kind": "fixed",
                "part_id": "p",
                "face_ids": [3, 4],
            }
        },
        "load_cases": {},
        "mesh_ids": [],
        "brep_ids": [],
        "result_ids": [],
    }
    out = tmp_path / "legacy.femas"
    with zipfile.ZipFile(out, "w") as zf:
        zf.writestr("manifest.json", json.dumps(legacy_manifest))

    proj = load(out)
    assert "abc123" in proj.boundary_conditions
    bc = proj.boundary_conditions["abc123"]
    assert isinstance(bc, DisplacementConstraint)
    assert bc.fix_ux and bc.fix_uy and bc.fix_uz
    assert bc.face_ids == [3, 4]


def test_displacement_constraint_partial_lock():
    """Lock only Uz (a vertical roller). Ux and Uy stay free."""
    bc = DisplacementConstraint(name="roller", part_id="p", face_ids=[0], fix_uz=True)
    assert not bc.fix_ux and not bc.fix_uy and bc.fix_uz
    assert bc.kind == "displacement"


def test_force_load_point_mode_with_explicit_node():
    """target_mode='point' + target_node_ids=[42] selects exactly that mesh node."""
    bc = ForceLoad(
        name="pt", part_id="p", face_ids=[1],
        fx=0.0, fy=0.0, fz=-500.0,
        target_mode="point", target_node_ids=[42],
    )
    assert bc.target_mode == "point"
    assert bc.target_node_ids == [42]
    # apply_as kept in sync for legacy callers
    assert bc.apply_as == "point"


def test_round_trip_preserves_materials(tmp_path: Path):
    proj = Project(name="mat-round-trip")
    lib = MaterialLibrary()
    for m in lib.all():
        proj.materials[m.id] = m

    out = tmp_path / "mat.femas"
    save(proj, out)
    loaded = load(out)

    assert "steel_1045" in loaded.materials
    s = loaded.materials["steel_1045"]
    assert s.E == pytest.approx(205e9)
    assert s.coffin_manson is not None
    assert s.coffin_manson.b == pytest.approx(-0.092)
    p22 = loaded.materials["steel_p22"]
    assert p22.larson_miller is not None
    assert p22.larson_miller.C == pytest.approx(20.0)
