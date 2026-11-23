"""3D potential-flow panel solver (CFD-lite).

Uses a simplified "lumped source per panel" approximation: each surface
triangle of the part is treated as a point source at its centroid with
strength σ_j (m³/s). The no-flow-through-surface BC at each panel centroid
gives an N×N linear system; solving for σ then lets us evaluate the velocity
field at any external point as the superposition U_∞ + Σ source_j_at_centroid.

This is **not** a full Hess-Smith panel method — those compute the closed-
form induced velocity of a *distributed* constant-source over a triangle.
The lumped-source approximation has well-known error near the surface
(panel-method "singularity-at-the-panel" issue) but is fine for streamline
visualisation outside a 1-2 panel-edge band, which is what the user sees.

All quantities SI. Inviscid by construction — d'Alembert's paradox means
this solver yields **zero net drag** on a closed body. We add an empirical
drag estimate alongside via `drag.py`.

References:
    Katz & Plotkin, *Low-Speed Aerodynamics*, Ch. 11
    Hess & Smith 1962, "Calculation of nontifling potential flows about
                       arbitrary three-dimensional bodies"
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.linalg as sla


@dataclass
class PanelSolution:
    """Output of `solve_panel_flow`. Use `velocity_at(x)` to query the field."""

    centroids: np.ndarray         # (N, 3) panel centroid positions
    normals: np.ndarray           # (N, 3) outward unit normals
    areas: np.ndarray             # (N,) panel areas (m²)
    sigma: np.ndarray             # (N,) source strengths (m³/s) — solved
    free_stream: np.ndarray       # (3,) U_∞
    density: float                # ρ (kg/m³) — for pressure via Bernoulli

    def velocity_at(self, points: np.ndarray) -> np.ndarray:
        """Evaluate the velocity field u(x) = U_∞ + Σ σ_j · grad(1/(4π r))_j at
        a batch of (P, 3) query points. Returns (P, 3) velocities."""
        return _velocity_from_sources(points, self.centroids, self.sigma) + self.free_stream

    def pressure_at(self, points: np.ndarray, p_inf: float = 0.0) -> np.ndarray:
        """Bernoulli pressure at points, with p_inf the free-stream pressure (default 0)."""
        u = self.velocity_at(points)
        u_mag2 = np.sum(u * u, axis=1)
        u_inf2 = float(np.dot(self.free_stream, self.free_stream))
        return p_inf + 0.5 * self.density * (u_inf2 - u_mag2)


def _build_panels_from_surface(
    nodes: np.ndarray, surface_groups: dict
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract triangular panels from MeshData.surface_groups.

    Returns (centroids, normals, areas), each (N, 3) / (N, 3) / (N,).
    Normals point OUTWARD (we trust gmsh's surface element orientation since
    the mesher already enforces outward-facing normals on the body's outer
    surface).
    """
    tris = []
    for grp in surface_groups.values():
        # Use only the corner nodes (first 3 columns) — TET10 gives TRI6 here
        tris.append(np.asarray(grp[:, :3], dtype=np.int64))
    if not tris:
        empty3 = np.zeros((0, 3), dtype=np.float64)
        return empty3, empty3, np.zeros(0, dtype=np.float64)
    tri = np.vstack(tris)

    p1 = nodes[tri[:, 0]]
    p2 = nodes[tri[:, 1]]
    p3 = nodes[tri[:, 2]]
    centroids = (p1 + p2 + p3) / 3.0
    cross = np.cross(p2 - p1, p3 - p1)
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    # Normals (outward — trust mesher orientation for a closed body)
    norms = cross / np.maximum(np.linalg.norm(cross, axis=1, keepdims=True), 1e-30)
    return centroids, norms, areas


def _velocity_from_sources(
    query: np.ndarray,           # (P, 3)
    sources: np.ndarray,         # (N, 3)
    sigma: np.ndarray,           # (N,)
) -> np.ndarray:
    """Vectorised superposition of point-source induced velocities.

    For point source σ at x_j, the induced velocity at point x is
        u(x) = σ / (4π) · (x − x_j) / |x − x_j|³
    """
    # Pairwise displacements (P, N, 3)
    d = query[:, None, :] - sources[None, :, :]
    r2 = np.sum(d * d, axis=2)
    # Avoid singular self-influence (shouldn't be queried at exact source)
    r2 = np.maximum(r2, 1e-18)
    r = np.sqrt(r2)
    factor = sigma / (4.0 * np.pi * r ** 3)        # (P, N)
    u = (factor[:, :, None] * d).sum(axis=1)
    return u


def solve_panel_flow(
    mesh,
    free_stream: tuple[float, float, float],
    density: float,
) -> PanelSolution:
    """Solve the source-strength linear system for the no-penetration BC.

    For each panel i: U_∞ · n_i + Σ_{j} σ_j · k_ij = 0
    where k_ij is the j-th source's induced normal velocity at panel i's
    centroid. The diagonal i=j uses the constant-panel limit σ_i / 2A_i in
    the +n_i direction (lumped equivalent of the Hess-Smith self-term).
    """
    centroids, normals, areas = _build_panels_from_surface(
        mesh.nodes, mesh.surface_groups
    )
    N = centroids.shape[0]
    if N == 0:
        raise ValueError("No surface panels — was the part meshed with surface groups?")

    U_inf = np.asarray(free_stream, dtype=np.float64)

    # Influence coefficients: A_ij = induced normal velocity at panel i's
    # centroid from a unit-strength point source at panel j's centroid.
    # Off-diagonal: u_ij = (1/(4π)) (c_i - c_j)/|c_i - c_j|³, dotted with n_i.
    # Diagonal: limit for a constant-strength source-distributed panel
    # (Hess-Smith): u_self · n = 1/(2A_i) — but here our sources are lumped,
    # so we use a regularised self-term that gives the same closed-body
    # closure: k_ii ≈ 1/(2 A_i).
    d = centroids[:, None, :] - centroids[None, :, :]
    r2 = np.sum(d * d, axis=2)
    np.fill_diagonal(r2, 1.0)             # avoid div-by-zero; we'll overwrite diag
    r = np.sqrt(r2)
    coeff = 1.0 / (4.0 * np.pi * r ** 3)
    # Dot with n_i: for each (i, j), n_i · d_ij
    n_dot_d = np.einsum("id,ijd->ij", normals, d)
    A = coeff * n_dot_d
    # Diagonal — Hess-Smith self-term limit
    np.fill_diagonal(A, 1.0 / (2.0 * areas))

    # RHS: -U_∞ · n_i
    b = -(normals @ U_inf)

    # Solve. The matrix is dense (N×N); for typical N up to ~5k this is fine
    # on a laptop. Larger meshes need surface decimation first.
    sigma = sla.solve(A, b, assume_a="gen")

    return PanelSolution(
        centroids=centroids,
        normals=normals,
        areas=areas,
        sigma=sigma,
        free_stream=U_inf,
        density=float(density),
    )
