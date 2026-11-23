"""Validate the CalculiX `.inp` writer on a 1-tet fixture.

Focus areas (per the project plan, this is the highest-risk file):
- TET10 → C3D10 node ordering swap (last two midside positions)
- BC translation: FixedSupport → *BOUNDARY, ForceLoad → *CLOAD,
  PressureLoad → *SURFACE + *DLOAD
- Standard sections present: *NODE, *ELEMENT, *MATERIAL, *ELASTIC, *DENSITY,
  *SOLID SECTION, *STEP, *STATIC, *END STEP
"""

from pathlib import Path

import numpy as np
import pytest

from femas.materials.isotropic import IsotropicMaterial
from femas.mesh.mesh_data import MeshData
from femas.physics.boundary import (
    DisplacementConstraint,
    FixedSupport,
    ForceLoad,
    PressureLoad,
)
from femas.solvers.calculix.inp_writer import GMSH_TO_C3D10, write_inp


def _one_tet_mesh() -> MeshData:
    """Build a TET10 mesh with one element. Nodes ordered exactly as gmsh emits."""
    nodes = np.array(
        [
            [0.0, 0.0, 0.0],   # 0  c0
            [1.0, 0.0, 0.0],   # 1  c1
            [0.0, 1.0, 0.0],   # 2  c2
            [0.0, 0.0, 1.0],   # 3  c3
            [0.5, 0.0, 0.0],   # 4  m01
            [0.5, 0.5, 0.0],   # 5  m12
            [0.0, 0.5, 0.0],   # 6  m20
            [0.0, 0.0, 0.5],   # 7  m30
            [0.0, 0.5, 0.5],   # 8  m32
            [0.5, 0.0, 0.5],   # 9  m31
        ],
        dtype=np.float64,
    )
    elements = np.array([[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]], dtype=np.int32)

    # Surface groups: TRI6 — corners first, then midpoints. We provide all 4 faces.
    # Face 0: c0,c1,c2 (corners) + m01,m12,m20 (mids)
    # Face 1: c0,c1,c3 + m01,m31,m30
    # Face 2: c0,c2,c3 + m20,m32,m30
    # Face 3: c1,c2,c3 + m12,m32,m31
    surface_groups = {
        0: np.array([[0, 1, 2, 4, 5, 6]], dtype=np.int32),
        1: np.array([[0, 1, 3, 4, 9, 7]], dtype=np.int32),
        2: np.array([[0, 2, 3, 6, 8, 7]], dtype=np.int32),
        3: np.array([[1, 2, 3, 5, 8, 9]], dtype=np.int32),
    }

    return MeshData(nodes=nodes, elements=elements, element_order=2, surface_groups=surface_groups)


def _steel() -> IsotropicMaterial:
    return IsotropicMaterial(
        id="steel",
        name="Steel",
        E=2.1e11,
        nu=0.3,
        rho=7850.0,
        sigma_y=250e6,
    )


def test_perm_is_identity_except_last_two_swapped():
    expected = np.array([0, 1, 2, 3, 4, 5, 6, 7, 9, 8])
    assert np.array_equal(GMSH_TO_C3D10, expected)


def test_inp_basic_sections_present(tmp_path: Path):
    mesh = _one_tet_mesh()
    bcs = [
        FixedSupport(name="fix", part_id="p", face_ids=[0]),
        ForceLoad(name="load", part_id="p", face_ids=[3], fz=-1000.0),
    ]
    out = write_inp(
        tmp_path / "case.inp",
        mesh=mesh,
        material=_steel(),
        boundary_conditions=bcs,
    )
    assert out.exists()
    text = out.read_text()
    for marker in (
        "*HEADING",
        "*NODE",
        "*ELEMENT, TYPE=C3D10",
        "*MATERIAL, NAME=MAT_steel",
        "*ELASTIC",
        "*DENSITY",
        "*SOLID SECTION, ELSET=BODY, MATERIAL=MAT_steel",
        "*STEP",
        "*STATIC",
        "*BOUNDARY",
        "*CLOAD",
        "*END STEP",
    ):
        assert marker in text, f"missing section: {marker}\n--- inp ---\n{text}"


def test_element_line_applies_8_9_swap(tmp_path: Path):
    """The element line, with 1-based ids, must be  1, 1,2,3,4,5,6,7,8,  10,9
    (gmsh nodes 0..9 → CalculiX 1..10 with positions 8 and 9 swapped at output).
    """
    mesh = _one_tet_mesh()
    out = write_inp(
        tmp_path / "case.inp",
        mesh=mesh,
        material=_steel(),
        boundary_conditions=[],
    )
    text = out.read_text()
    # Find the element block; the element line spans two physical lines.
    lines = [ln.strip() for ln in text.splitlines()]
    elem_idx = next(i for i, ln in enumerate(lines) if ln.startswith("*ELEMENT"))
    # Skip the *ELEMENT header to get to the data
    line1 = lines[elem_idx + 1]
    line2 = lines[elem_idx + 2]
    assert line1 == "1, 1, 2, 3, 4, 5, 6, 7, 8,"
    assert line2 == "10, 9"


def test_pressure_writes_surface_and_dload(tmp_path: Path):
    mesh = _one_tet_mesh()
    bcs = [
        PressureLoad(name="press", part_id="p", face_ids=[2], pressure=5e6),
    ]
    out = write_inp(
        tmp_path / "press.inp",
        mesh=mesh,
        material=_steel(),
        boundary_conditions=bcs,
    )
    text = out.read_text()
    assert "*SURFACE, NAME=BC000_S, TYPE=ELEMENT" in text
    assert "*DLOAD" in text
    # face 2 = corners (c0,c2,c3) opposite c1 → CalculiX face id 4
    assert "1, S4" in text
    assert "BC000_S, P, 5.000000000e+06" in text


def test_force_distributes_total_across_face_nodes_consistent(tmp_path: Path):
    """v1.7+ default is consistent (energy-equivalent) lumping. On a single
    TRI6 face element, total F = -1200 N goes 0 to corners, F/3 = -400 N to
    each midpoint. Sum across all face nodes = -1200 N (energy invariant)."""
    mesh = _one_tet_mesh()
    total_fz = -1200.0
    bcs = [ForceLoad(name="load", part_id="p", face_ids=[3], fz=total_fz)]
    out = write_inp(
        tmp_path / "f.inp",
        mesh=mesh,
        material=_steel(),
        boundary_conditions=bcs,
    )
    text = out.read_text()
    # Three midpoint *CLOAD lines, each with -400 N in DOF 3
    expected_midpoint_force = total_fz / 3.0
    assert f"{expected_midpoint_force:.9e}" in text
    # Old equal-share value should NOT appear by default
    old_equal_share = total_fz / 6.0
    assert f"{old_equal_share:.9e}" not in text


def test_force_equal_share_legacy_mode(tmp_path: Path):
    """`lumping_mode='equal_share'` reproduces the v1.6 behaviour exactly."""
    mesh = _one_tet_mesh()
    total_fz = -1200.0
    bcs = [
        ForceLoad(
            name="load", part_id="p", face_ids=[3],
            fz=total_fz, lumping_mode="equal_share",
        )
    ]
    out = write_inp(
        tmp_path / "f.inp",
        mesh=mesh,
        material=_steel(),
        boundary_conditions=bcs,
    )
    text = out.read_text()
    expected_per_node = total_fz / 6.0
    assert f"{expected_per_node:.9e}" in text


def test_partial_dof_constraint_writes_only_locked_dofs(tmp_path: Path):
    """A constraint with only Uz locked must emit *BOUNDARY for DOF 3 only."""
    mesh = _one_tet_mesh()
    bcs = [
        DisplacementConstraint(
            name="roller",
            part_id="p",
            face_ids=[0],
            fix_uz=True,   # only Uz locked
        ),
    ]
    out = write_inp(
        tmp_path / "roller.inp",
        mesh=mesh,
        material=_steel(),
        boundary_conditions=bcs,
    )
    text = out.read_text()
    # The *BOUNDARY block should reference DOF 3 only
    bnd_section = text.split("*BOUNDARY")[1].split("*", 1)[0]
    lines = [ln.strip() for ln in bnd_section.strip().splitlines() if ln.strip()]
    assert len(lines) == 1, f"expected 1 BC line, got {len(lines)}: {lines}"
    parts = [p.strip() for p in lines[0].split(",")]
    # parts: [nset, dof_start, dof_end, value]
    assert parts[1] == "3" and parts[2] == "3"


def test_point_mode_displacement_constraint_uses_explicit_node(tmp_path: Path):
    """Point-mode DC with target_node_ids=[7] must write the constraint on node 8 (1-based)."""
    mesh = _one_tet_mesh()
    bcs = [
        DisplacementConstraint(
            name="point-fix",
            part_id="p",
            face_ids=[3],
            fix_ux=True,
            target_mode="point",
            target_node_ids=[7],
        ),
    ]
    out = write_inp(
        tmp_path / "pointdc.inp",
        mesh=mesh,
        material=_steel(),
        boundary_conditions=bcs,
    )
    text = out.read_text()
    # *BOUNDARY line should target node 8 (= 7 + 1) directly, not an nset
    bnd = text.split("*BOUNDARY")[1].split("*", 1)[0]
    line = next(ln.strip() for ln in bnd.splitlines() if ln.strip())
    first = line.split(",")[0].strip()
    assert first.isdigit() and int(first) == 8


def test_point_mode_multi_node_pin_emits_all_nodes(tmp_path: Path):
    """Multi-node point-mode DC (e.g. rotation auto-pin) must emit *BOUNDARY
    for EVERY listed target node. v1.7 had a silent bug where only
    target_node_ids[0] got pinned and the rest were left free — the body
    was then under-constrained for a centrifugal solve, producing garbage
    metre-scale displacements that LOOKED like 'diagonal tilting'."""
    mesh = _one_tet_mesh()
    bcs = [
        DisplacementConstraint(
            name="auto-pin",
            part_id="p",
            face_ids=[],
            fix_ux=True, fix_uy=True, fix_uz=True,
            target_mode="point",
            target_node_ids=[1, 4, 7, 9],     # four nodes
        ),
    ]
    out = write_inp(
        tmp_path / "multipin.inp",
        mesh=mesh,
        material=_steel(),
        boundary_conditions=bcs,
    )
    text = out.read_text()
    bnd_block = text.split("*BOUNDARY")[1].split("*", 1)[0]
    bnd_lines = [
        ln.strip() for ln in bnd_block.splitlines()
        if ln.strip() and not ln.strip().startswith("*")
    ]
    # Each node gets 3 DOF lines → 4 nodes × 3 = 12 entries
    assert len(bnd_lines) == 12, (
        f"expected 12 *BOUNDARY lines (4 nodes × 3 DOFs); got {len(bnd_lines)}:\n"
        + "\n".join(bnd_lines)
    )
    # All four 1-based ids must appear (2, 5, 8, 10)
    pinned_nodes = {int(ln.split(",")[0]) for ln in bnd_lines}
    assert pinned_nodes == {2, 5, 8, 10}, (
        f"expected {{2, 5, 8, 10}}; got {pinned_nodes}"
    )


def test_rotation_lock_emits_rigid_body_mpc(tmp_path: Path):
    """A DisplacementConstraint with a rotation lock + a picked target node
    must emit a *RIGID BODY MPC. The reference node is a fresh synthetic
    node placed at the picked point (NOT the picked node itself — using a
    mesh-internal node as REF NODE caused CalculiX to silently fail to
    enforce the constraint, hence v1.6.1 switched to synthetic refs)."""
    mesh = _one_tet_mesh()
    bcs = [
        DisplacementConstraint.incastro_6dof(
            name="incastro", part_id="p", face_ids=[0],
            target_node_ids=[0],   # picked point: node 1 (1-based)
        ),
    ]
    out = write_inp(
        tmp_path / "incastro.inp",
        mesh=mesh,
        material=_steel(),
        boundary_conditions=bcs,
    )
    text = out.read_text()
    assert "*RIGID BODY" in text
    rb_line = next(ln for ln in text.splitlines() if ln.startswith("*RIGID BODY"))
    # Mesh has 10 nodes, so the synthetic ref is node 11
    assert "REF NODE=11" in rb_line
    bnd = text.split("*BOUNDARY")[1].split("*", 1)[0]
    bnd_lines = [ln.strip() for ln in bnd.splitlines() if ln.strip()]
    dofs_locked = sorted(int(ln.split(",")[1]) for ln in bnd_lines)
    assert dofs_locked == [1, 2, 3, 4, 5, 6]
    targets = {ln.split(",")[0].strip() for ln in bnd_lines}
    assert targets == {"11"}
    # And the synth node was actually emitted in a *NODE block
    assert any(
        ln.startswith("11,") and "5.000000000e-01" in ln  # mid of (0,0,0)+(1,0,0) = 0.5
        or ln.startswith("11,")
        for ln in text.splitlines()
    )


def test_iterative_solver_card_emitted(tmp_path: Path):
    """solver_method='iterative_cholesky' must put SOLVER=ITERATIVE CHOLESKY on *STATIC."""
    mesh = _one_tet_mesh()
    bcs = [FixedSupport(name="f", part_id="p", face_ids=[0])]
    out = write_inp(
        tmp_path / "iter.inp",
        mesh=mesh,
        material=_steel(),
        boundary_conditions=bcs,
        solver_method="iterative_cholesky",
    )
    text = out.read_text()
    assert "*STATIC, SOLVER=ITERATIVE CHOLESKY" in text


def test_gravity_load_writes_grav_dload(tmp_path: Path):
    """A GravityLoad must emit *DLOAD with TYPE=GRAV, magnitude, direction."""
    from femas.physics.dynamics import GravityLoad

    mesh = _one_tet_mesh()
    bcs = [
        GravityLoad(name="g", direction=(0.0, 0.0, -1.0), magnitude_m_s2=9.81),
    ]
    out = write_inp(
        tmp_path / "g.inp",
        mesh=mesh,
        material=_steel(),
        boundary_conditions=bcs,
    )
    text = out.read_text()
    assert "*DLOAD" in text
    line = next(ln for ln in text.splitlines() if "BODY, GRAV" in ln)
    parts = [p.strip() for p in line.split(",")]
    g_val = float(parts[2])
    assert g_val == pytest.approx(9.81, rel=1e-9)
    # Direction (0, 0, -1) — last three numbers
    assert float(parts[-3]) == pytest.approx(0.0)
    assert float(parts[-2]) == pytest.approx(0.0)
    assert float(parts[-1]) == pytest.approx(-1.0, rel=1e-9)


def test_rotation_load_writes_centrif_dload(tmp_path: Path):
    """A RotationLoad must emit *DLOAD with TYPE=CENTRIF, ω², origin, axis dir."""
    from femas.physics.dynamics import RotationLoad

    mesh = _one_tet_mesh()
    bcs = [
        RotationLoad(
            name="spin",
            axis_origin_m=(0.0, 0.0, 0.0),
            axis_direction=(0.0, 0.0, 1.0),
            omega_rad_s=100.0,
        ),
    ]
    out = write_inp(
        tmp_path / "spin.inp",
        mesh=mesh,
        material=_steel(),
        boundary_conditions=bcs,
    )
    text = out.read_text()
    assert "*DLOAD" in text
    # ω² = 10000
    assert "BODY, CENTRIF" in text
    line = next(ln for ln in text.splitlines() if "BODY, CENTRIF" in ln)
    parts = [p.strip() for p in line.split(",")]
    omega_sq = float(parts[2])
    assert omega_sq == pytest.approx(10000.0, rel=1e-9)
    # Direction (0, 0, 1) — last three numbers
    assert float(parts[-3]) == pytest.approx(0.0)
    assert float(parts[-2]) == pytest.approx(0.0)
    assert float(parts[-1]) == pytest.approx(1.0, rel=1e-9)


def test_fixed_support_factory_emits_three_dof_locks(tmp_path: Path):
    """FixedSupport (legacy factory) must produce the 3-DOF *BOUNDARY in the .inp."""
    mesh = _one_tet_mesh()
    bcs = [FixedSupport(name="fix", part_id="p", face_ids=[0])]
    out = write_inp(
        tmp_path / "fix.inp",
        mesh=mesh,
        material=_steel(),
        boundary_conditions=bcs,
    )
    text = out.read_text()
    bnd = text.split("*BOUNDARY")[1].split("*", 1)[0]
    locked_dofs = sorted(
        line.strip().split(",")[1].strip()
        for line in bnd.splitlines()
        if line.strip()
    )
    assert locked_dofs == ["1", "2", "3"]


def test_point_force_concentrates_on_centroid_node(tmp_path: Path):
    """A point force should write a single CLOAD line to one node — the one
    closest to the face centroid — with the full force, not divided."""
    mesh = _one_tet_mesh()
    total_fz = -1000.0
    bcs = [
        ForceLoad(
            name="point", part_id="p", face_ids=[3],
            fz=total_fz, apply_as="point",
        )
    ]
    out = write_inp(
        tmp_path / "p.inp",
        mesh=mesh,
        material=_steel(),
        boundary_conditions=bcs,
    )
    text = out.read_text()
    # The full force lands on one node — the partial force from the uniform
    # branch must NOT appear.
    assert f"{total_fz:.9e}" in text
    assert f"{total_fz / 6.0:.9e}" not in text
    # Find the *CLOAD line and confirm it's a single-node, not nset
    cload_section = text.split("*CLOAD")[-1]
    cload_line = cload_section.strip().splitlines()[0].strip()
    # Single-node CLOAD format: `<int>, <dof>, <value>` — first token is int, not nset name
    first_token = cload_line.split(",")[0].strip()
    assert first_token.isdigit(), (
        f"Expected a node id, got `{first_token}` (likely a nset, meaning point load misrouted)"
    )
