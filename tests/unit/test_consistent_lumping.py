"""Verify consistent (energy-equivalent) nodal lumping for face force loads.

Reference: Bathe, *Finite Element Procedures*, §4.2.2.

For a TRI6 surface element of area A under constant traction t = F/A:
- Each corner (shape functions N₁, N₂, N₃) gets:    ∫ N_i dA · t = 0
- Each midpoint (N₄, N₅, N₆) gets:                  ∫ N_i dA · t = (A/3)·t
Sum = (A/3)·3·t = A·t = F ✓

For a TRI3 element under constant traction:
- Each corner gets (A/3)·t.
"""

import numpy as np
import pytest

from femas.mesh.mesh_data import MeshData
from femas.solvers.calculix.inp_writer import _consistent_face_lumping


def _single_tri6_face_mesh() -> MeshData:
    """Mesh containing one TRI6 surface element (no volume)."""
    # Corner triangle (0,0,0)-(1,0,0)-(0,1,0) → area = 0.5
    nodes = np.array(
        [
            [0.0, 0.0, 0.0],   # 0  c0
            [1.0, 0.0, 0.0],   # 1  c1
            [0.0, 1.0, 0.0],   # 2  c2
            [0.5, 0.0, 0.0],   # 3  m01
            [0.5, 0.5, 0.0],   # 4  m12
            [0.0, 0.5, 0.0],   # 5  m20
        ],
        dtype=np.float64,
    )
    elements = np.zeros((1, 10), dtype=np.int32)   # dummy volume — unused
    surface_groups = {
        7: np.array([[0, 1, 2, 3, 4, 5]], dtype=np.int32),   # TRI6 (6 cols)
    }
    return MeshData(
        nodes=nodes, elements=elements, element_order=2, surface_groups=surface_groups,
    )


def _single_tri3_face_mesh() -> MeshData:
    nodes = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    elements = np.zeros((1, 4), dtype=np.int32)   # dummy
    surface_groups = {
        7: np.array([[0, 1, 2]], dtype=np.int32),   # TRI3 (3 cols)
    }
    return MeshData(
        nodes=nodes, elements=elements, element_order=1, surface_groups=surface_groups,
    )


def test_tri6_corners_get_zero_midpoints_get_third():
    """Single TRI6, area = 0.5, total force = (0, 0, -1)."""
    mesh = _single_tri6_face_mesh()
    per_node = _consistent_face_lumping(mesh, [7], (0.0, 0.0, -1.0))

    # Corners (nodes 0, 1, 2) — should be absent or zero
    for corner in (0, 1, 2):
        assert corner not in per_node or per_node[corner] == (0.0, 0.0, 0.0), (
            f"corner node {corner} should have zero force, got {per_node.get(corner)}"
        )
    # Midpoints (3, 4, 5) — each gets (A/3) · t = (0.5/3) · F/A = F/3
    expected_z = -1.0 / 3.0
    for mid in (3, 4, 5):
        assert mid in per_node, f"midpoint node {mid} missing from result"
        fxn, fyn, fzn = per_node[mid]
        assert fxn == pytest.approx(0.0, abs=1e-12)
        assert fyn == pytest.approx(0.0, abs=1e-12)
        assert fzn == pytest.approx(expected_z, rel=1e-9)
    # Sum across all nodes = total force (energy equivalence)
    total_fz = sum(v[2] for v in per_node.values())
    assert total_fz == pytest.approx(-1.0, rel=1e-9)


def test_tri3_each_corner_gets_third_of_force():
    """Single TRI3, area = 0.5, total force = (10, 0, 0)."""
    mesh = _single_tri3_face_mesh()
    per_node = _consistent_face_lumping(mesh, [7], (10.0, 0.0, 0.0))
    for corner in (0, 1, 2):
        assert corner in per_node
        fxn, _, _ = per_node[corner]
        assert fxn == pytest.approx(10.0 / 3.0, rel=1e-9)
    total_fx = sum(v[0] for v in per_node.values())
    assert total_fx == pytest.approx(10.0, rel=1e-9)


def test_lumping_distributes_total_force_exactly():
    """Across many TRI6 elements on a face, the SUM of nodal forces must
    equal the prescribed total force, regardless of how the face is
    triangulated. This is the energy-equivalence invariant."""
    # Build a 2x2 quad split into 4 TRI6 elements
    # Quad corners at (0,0)-(2,0)-(2,2)-(0,2) → area = 4
    nodes = []
    # Layout:
    # 0,0  1,0  2,0
    # 0,1  1,1  2,1
    # 0,2  1,2  2,2
    pts = [
        (0, 0), (1, 0), (2, 0),
        (0, 1), (1, 1), (2, 1),
        (0, 2), (1, 2), (2, 2),
    ]
    for x, y in pts:
        nodes.append([float(x), float(y), 0.0])
    nodes_arr = np.asarray(nodes, dtype=np.float64)

    # Build 4 TRI6 elements covering the 2x2 quad. Each TRI6 needs 6 nodes
    # (3 corners + 3 midpoints). Use the lattice nodes as both corners and
    # midpoints — the geometry stays linear so areas are predictable.
    # Element corner triplets:
    tri6_data = []
    for c0, c1, c2 in [(0, 2, 6), (2, 8, 6)]:   # split big quad into 2 large TRI6
        # Midpoints between the corners:
        # midpoint(c0,c1), midpoint(c1,c2), midpoint(c2,c0)
        # Use existing lattice node indices for those midpoints.
        if (c0, c1) == (0, 2):
            m01, m12, m20 = 1, 5, 3
        else:  # (2, 8)
            m01, m12, m20 = 5, 7, 3
        tri6_data.append([c0, c1, c2, m01, m12, m20])
    elements = np.zeros((1, 10), dtype=np.int32)
    surface_groups = {
        0: np.asarray(tri6_data, dtype=np.int32),
    }
    mesh = MeshData(
        nodes=nodes_arr, elements=elements, element_order=2,
        surface_groups=surface_groups,
    )

    F_total = (123.0, -45.0, 67.0)
    per_node = _consistent_face_lumping(mesh, [0], F_total)
    sum_fx = sum(v[0] for v in per_node.values())
    sum_fy = sum(v[1] for v in per_node.values())
    sum_fz = sum(v[2] for v in per_node.values())
    assert sum_fx == pytest.approx(F_total[0], rel=1e-9)
    assert sum_fy == pytest.approx(F_total[1], rel=1e-9)
    assert sum_fz == pytest.approx(F_total[2], rel=1e-9)
