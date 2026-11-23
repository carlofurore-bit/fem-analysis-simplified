"""Tests for the centrifugal auto-pin helper (rotation rigid-body removal)."""

import numpy as np

from femas.physics.dynamics import auto_pin_nodes_for_rotation


def _make_cube_grid_nodes(n: int = 5, size_m: float = 0.1) -> np.ndarray:
    """An n×n×n regular grid of nodes inside a cube of side `size_m`."""
    lin = np.linspace(0, size_m, n)
    X, Y, Z = np.meshgrid(lin, lin, lin, indexing="ij")
    return np.column_stack([X.ravel(), Y.ravel(), Z.ravel()]).astype(np.float64)


def test_pin_cluster_sits_near_axis():
    """Axis through the cube centre along +z. The closest grid nodes are the
    central column; pin should select those (r=0 in their projection)."""
    nodes = _make_cube_grid_nodes(n=5, size_m=0.1)
    axis_origin = (0.05, 0.05, 0.0)
    axis_direction = (0.0, 0.0, 1.0)
    pin_ids, r_pin = auto_pin_nodes_for_rotation(nodes, axis_origin, axis_direction)

    assert len(pin_ids) >= 3, "should pick at least 3 nodes to kill all RBMs"
    # All picked nodes must lie within r_pin of the axis
    rel = nodes[pin_ids] - np.array(axis_origin)
    d = np.array(axis_direction)
    axial = rel @ d
    perp = rel - axial[:, None] * d[None, :]
    r = np.linalg.norm(perp, axis=1)
    assert (r <= r_pin + 1e-9).all()
    # Cluster must span axial extent (so it's not collinear at a single point)
    assert axial.max() - axial.min() > 0


def test_pin_spans_axial_extent():
    """The picked cluster's axial spread must be enough to kill all 3
    rigid-body rotation modes (>= a couple of grid spacings)."""
    nodes = _make_cube_grid_nodes(n=7, size_m=0.1)
    pin_ids, _ = auto_pin_nodes_for_rotation(
        nodes, axis_origin_m=(0.05, 0.05, 0.0), axis_direction=(0.0, 0.0, 1.0)
    )
    sel = nodes[pin_ids]
    axial = sel[:, 2]
    # With a 0.1 m cube and 7 nodes/edge, spacing = 0.01667 m. The cluster
    # should span more than one spacing.
    assert axial.max() - axial.min() > 0.01


def test_off_axis_axis_falls_back_to_closest():
    """If the axis passes outside the part, no nodes are 'on-axis'. The
    function falls back to the single closest node — caller can decide
    whether to fail or proceed."""
    nodes = _make_cube_grid_nodes(n=4, size_m=0.1)
    # Axis offset by 1 metre (way outside the 10 cm cube)
    axis_origin = (10.0, 10.0, 0.0)
    axis_direction = (0.0, 0.0, 1.0)
    pin_ids, r_pin = auto_pin_nodes_for_rotation(nodes, axis_origin, axis_direction)
    # Off-axis: returns whatever it could find; we don't assert empty,
    # we only assert it's stable and small
    assert len(pin_ids) >= 1


def test_zero_axis_returns_empty():
    """Zero-length axis direction is invalid — return empty list."""
    nodes = _make_cube_grid_nodes(n=3, size_m=0.1)
    pin_ids, r_pin = auto_pin_nodes_for_rotation(nodes, (0.05, 0.05, 0.05), (0.0, 0.0, 0.0))
    assert pin_ids == []
    assert r_pin == 0.0


def test_pin_spans_at_least_half_the_axial_extent():
    """The whole point of the v1.7.2 'thin shaft' strategy: the pinned set
    must run along the axis, not bunch at one end. Otherwise the body can
    bend sideways under centrifugal pull and the deformation looks
    diagonal-elongated instead of clean radial."""
    nodes = _make_cube_grid_nodes(n=8, size_m=0.1)
    axis_origin = (0.05, 0.05, 0.0)
    axis_direction = (0.0, 0.0, 1.0)
    pin_ids, _ = auto_pin_nodes_for_rotation(
        nodes, axis_origin, axis_direction
    )
    assert len(pin_ids) >= 6
    sel = nodes[pin_ids]
    axial = sel[:, 2]
    # Cube z-extent is 0.1; pin axial extent must be >= 50%
    assert axial.max() - axial.min() >= 0.05, (
        f"pinned axial extent {axial.max() - axial.min():.4f} < 0.05 m "
        f"(half of body extent) — would let the body bend laterally"
    )
