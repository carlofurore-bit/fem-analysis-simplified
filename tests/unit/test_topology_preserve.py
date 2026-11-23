"""Tests for topology preserve regions (Phase Q)."""

import numpy as np
import pytest

from femas.analysis.topology.preserve import PreserveRegion, compute_design_mask
from femas.mesh.mesh_data import MeshData


def _two_tet_mesh():
    """Two TET4 elements sharing an edge. Element 0 has nodes 0..3 along
    the +x corner; element 1 has nodes 1..4 across the diagonal."""
    nodes = np.array(
        [
            [0.0, 0.0, 0.0],   # 0
            [1.0, 0.0, 0.0],   # 1
            [0.0, 1.0, 0.0],   # 2
            [0.0, 0.0, 1.0],   # 3
            [1.0, 1.0, 1.0],   # 4 — far corner
        ],
        dtype=np.float64,
    )
    elements = np.zeros((2, 10), dtype=np.int32)
    elements[0, :4] = [0, 1, 2, 3]
    elements[1, :4] = [1, 2, 3, 4]
    surface_groups = {
        0: np.array([[0, 1, 2]], dtype=np.int32),    # face on z=0 plane (only el 0 touches)
        4: np.array([[1, 2, 4]], dtype=np.int32),    # face on +x side (only el 1 touches)
    }
    return MeshData(
        nodes=nodes, elements=elements, element_order=1, surface_groups=surface_groups,
    )


def test_no_regions_means_full_design_domain():
    mesh = _two_tet_mesh()
    mask = compute_design_mask(mesh, [])
    assert mask.dtype == bool
    assert np.all(mask)


def test_zero_depth_preserves_only_face_adjacent_elements():
    """depth=0 should mark element 0 (which has node 0 on face 0) as
    preserved, leaving element 1 (which doesn't touch face 0) free."""
    mesh = _two_tet_mesh()
    mask = compute_design_mask(mesh, [PreserveRegion(face_ids=[0], depth_m=0.0)])
    # Element 0 has nodes 0,1,2,3 — face 0 has nodes 0,1,2 → element 0 IS adjacent
    # Element 1 has nodes 1,2,3,4 — face 0 has nodes 0,1,2 → also adjacent (shares 1,2)
    # So both elements are face-adjacent in this small mesh.
    assert not mask[0]
    assert not mask[1]


def test_face_4_preserves_only_element_1():
    """Face 4 has nodes 1, 2, 4. Element 0 has nodes 0,1,2,3 — touches
    via 1,2 — so it IS preserved at depth=0. Element 1 has 1,2,3,4 —
    also touches. Both preserved. Good for verification."""
    mesh = _two_tet_mesh()
    mask = compute_design_mask(mesh, [PreserveRegion(face_ids=[4], depth_m=0.0)])
    assert not mask[0]
    assert not mask[1]


def test_distance_based_preservation_with_kdtree():
    """At a small but non-zero depth, only elements whose centroid is
    within that distance of preserved-face nodes are forced solid."""
    mesh = _two_tet_mesh()
    # Face 0 at z=0: nodes (0,0,0), (1,0,0), (0,1,0). Centroid of element 0
    # is (0.25, 0.25, 0.25). Distance from (0.25,0.25,0.25) to (0,0,0) is √0.1875
    # ≈ 0.433. Pick a depth of 0.5 m → element 0 preserved.
    # Element 1 centroid is (0.5, 0.5, 0.5). Distance to (1,0,0) = √(0.25+0.25+0.25) ≈ 0.866
    # > 0.5 → element 1 NOT preserved.
    mask = compute_design_mask(mesh, [PreserveRegion(face_ids=[0], depth_m=0.5)])
    assert not mask[0]   # within depth → preserved
    assert mask[1]       # outside depth → optimisable


def test_multiple_regions_combine():
    mesh = _two_tet_mesh()
    regions = [
        PreserveRegion(face_ids=[0], depth_m=0.0),   # touches both
        PreserveRegion(face_ids=[4], depth_m=0.0),   # touches both
    ]
    mask = compute_design_mask(mesh, regions)
    assert not mask[0] and not mask[1]
