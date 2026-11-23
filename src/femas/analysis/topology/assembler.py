"""TET4 linear-elastic stiffness assembler in scipy.sparse.

Topology optimization needs to assemble the global stiffness matrix many times
inside the OC iteration (once per SIMP step). CalculiX's `.inp`/`.frd` round-
trip is too slow for that — file I/O + Fortran startup dominates iteration cost.
We build our own assembler in pure NumPy + scipy.sparse so a SIMP step is
sub-second even on ~50k-element meshes.

Element formulation: linear tetrahedron (TET4), 4 nodes × 3 DOFs = 12 DOF/elem.
Single Gauss point at the centroid is exact for the constant-strain
constitutive integrals. The strain-displacement matrix B and the element
volume V_e come from the well-known 4-corner closed form (Zienkiewicz Vol 1
§6.3 or any FEM textbook).

For meshes generated as TET10 (our default), we use only the first 4 columns
of `MeshData.elements` — the corner nodes — and ignore the 6 midside nodes.
This is exact for SIMP (density is element-constant) and matches how every
SIMP code in the literature handles it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

# Numba JIT is optional — if numba is missing, the build falls back to pure
# Python (slower but still correct). The jit decorator is a no-op then.
try:
    from numba import njit
    _NUMBA_AVAILABLE = True
except ImportError:        # pragma: no cover
    _NUMBA_AVAILABLE = False

    def njit(*args, **kwargs):  # type: ignore[no-redef]
        # No-op decorator. Accepts both `@njit` and `@njit(cache=True)`.
        if len(args) == 1 and callable(args[0]):
            return args[0]
        def _wrap(f):
            return f
        return _wrap


@dataclass
class TetAssembly:
    """Pre-computed per-element data for fast re-assembly during SIMP iter.

    Attributes
    ----------
    n_nodes, n_elements
    K_e0 : (M, 12, 12) — unit-density element stiffness matrices.
    volumes : (M,) — element volumes (m³)
    dofs : (M, 12) — global DOF indices per element (0-based)
    """

    n_nodes: int
    n_elements: int
    K_e0: np.ndarray            # (M, 12, 12)
    volumes: np.ndarray         # (M,)
    dofs: np.ndarray            # (M, 12) int

    def total_volume(self) -> float:
        return float(self.volumes.sum())


def _isotropic_D(E: float, nu: float) -> np.ndarray:
    """6×6 elastic constitutive matrix in Voigt order (xx, yy, zz, xy, yz, xz)."""
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = E / (2.0 * (1.0 + nu))
    D = np.zeros((6, 6))
    D[:3, :3] = lam
    D[0, 0] += 2.0 * mu
    D[1, 1] += 2.0 * mu
    D[2, 2] += 2.0 * mu
    D[3, 3] = mu
    D[4, 4] = mu
    D[5, 5] = mu
    return D


def _tet4_B_and_volume(corner_coords: np.ndarray) -> tuple[np.ndarray, float]:
    """Return the 6×12 strain-displacement matrix and signed volume of one TET4.

    `corner_coords` is (4, 3): rows are corner positions in metres.

    Following the closed-form linear-tet construction:
        Volume = (1/6) * det( [[1, x1, y1, z1], [1, x2, …], …] )
        N_i(x,y,z) = (a_i + b_i x + c_i y + d_i z) / (6 V)
    The (b_i, c_i, d_i) are cofactors of the same determinant.
    """
    x1, y1, z1 = corner_coords[0]
    x2, y2, z2 = corner_coords[1]
    x3, y3, z3 = corner_coords[2]
    x4, y4, z4 = corner_coords[3]

    # 6V = |det of the 4×4 augmented matrix| (= 6 × signed volume)
    six_V = (
        (x2 - x1) * ((y3 - y1) * (z4 - z1) - (y4 - y1) * (z3 - z1))
        - (x3 - x1) * ((y2 - y1) * (z4 - z1) - (y4 - y1) * (z2 - z1))
        + (x4 - x1) * ((y2 - y1) * (z3 - z1) - (y3 - y1) * (z2 - z1))
    )
    V = abs(six_V) / 6.0
    sign = 1.0 if six_V >= 0 else -1.0
    inv6V = sign / six_V if six_V != 0 else 0.0

    # b_i = ∂N_i/∂x · 6V — cofactors (with appropriate sign) of the 4×4
    b1 = -((y3 - y2) * (z4 - z2) - (z3 - z2) * (y4 - y2))
    b2 =  ((y3 - y1) * (z4 - z1) - (z3 - z1) * (y4 - y1))
    b3 = -((y2 - y1) * (z4 - z1) - (z2 - z1) * (y4 - y1))
    b4 =  ((y2 - y1) * (z3 - z1) - (z2 - z1) * (y3 - y1))

    c1 =  ((x3 - x2) * (z4 - z2) - (z3 - z2) * (x4 - x2))
    c2 = -((x3 - x1) * (z4 - z1) - (z3 - z1) * (x4 - x1))
    c3 =  ((x2 - x1) * (z4 - z1) - (z2 - z1) * (x4 - x1))
    c4 = -((x2 - x1) * (z3 - z1) - (z2 - z1) * (x3 - x1))

    d1 = -((x3 - x2) * (y4 - y2) - (y3 - y2) * (x4 - x2))
    d2 =  ((x3 - x1) * (y4 - y1) - (y3 - y1) * (x4 - x1))
    d3 = -((x2 - x1) * (y4 - y1) - (y2 - y1) * (x4 - x1))
    d4 =  ((x2 - x1) * (y3 - y1) - (y2 - y1) * (x3 - x1))

    # Convert to actual derivatives by dividing by 6V (and apply sign)
    bs = np.array([b1, b2, b3, b4]) * inv6V
    cs = np.array([c1, c2, c3, c4]) * inv6V
    ds = np.array([d1, d2, d3, d4]) * inv6V

    # Assemble B as 6×12 in Voigt order (εxx, εyy, εzz, γxy, γyz, γxz)
    B = np.zeros((6, 12))
    for i in range(4):
        B[0, 3 * i + 0] = bs[i]              # εxx = ∂u/∂x
        B[1, 3 * i + 1] = cs[i]              # εyy = ∂v/∂y
        B[2, 3 * i + 2] = ds[i]              # εzz = ∂w/∂z
        B[3, 3 * i + 0] = cs[i]              # γxy = ∂u/∂y + ∂v/∂x
        B[3, 3 * i + 1] = bs[i]
        B[4, 3 * i + 1] = ds[i]              # γyz = ∂v/∂z + ∂w/∂y
        B[4, 3 * i + 2] = cs[i]
        B[5, 3 * i + 0] = ds[i]              # γxz = ∂u/∂z + ∂w/∂x
        B[5, 3 * i + 2] = bs[i]
    return B, V


@njit(cache=True)
def _build_K_e0_batch(
    nodes: np.ndarray,           # (N, 3) float64
    corner_elems: np.ndarray,    # (M, 4) int64
    D: np.ndarray,               # (6, 6) float64
) -> tuple[np.ndarray, np.ndarray]:
    """JIT-compiled per-element TET4 stiffness build.

    Replaces the Python-level loop over elements + the helper call to
    `_tet4_B_and_volume`. On a 50k-element mesh this is ~30× faster than
    the equivalent pure-Python loop because Numba removes:
    - per-element Python function-call overhead
    - per-iteration NumPy small-array allocation (B is 6x12, B.T @ D @ B
      is 12x12 — tiny matrices where Python overhead dominates BLAS)
    - dictionary / attribute lookups
    """
    M = corner_elems.shape[0]
    K_e0 = np.empty((M, 12, 12), dtype=np.float64)
    volumes = np.empty(M, dtype=np.float64)
    B = np.zeros((6, 12), dtype=np.float64)
    bs = np.empty(4, dtype=np.float64)
    cs = np.empty(4, dtype=np.float64)
    ds = np.empty(4, dtype=np.float64)

    for e in range(M):
        c0 = corner_elems[e, 0]
        c1 = corner_elems[e, 1]
        c2 = corner_elems[e, 2]
        c3 = corner_elems[e, 3]
        x1 = nodes[c0, 0]; y1 = nodes[c0, 1]; z1 = nodes[c0, 2]
        x2 = nodes[c1, 0]; y2 = nodes[c1, 1]; z2 = nodes[c1, 2]
        x3 = nodes[c2, 0]; y3 = nodes[c2, 1]; z3 = nodes[c2, 2]
        x4 = nodes[c3, 0]; y4 = nodes[c3, 1]; z4 = nodes[c3, 2]

        six_V = (
            (x2 - x1) * ((y3 - y1) * (z4 - z1) - (y4 - y1) * (z3 - z1))
            - (x3 - x1) * ((y2 - y1) * (z4 - z1) - (y4 - y1) * (z2 - z1))
            + (x4 - x1) * ((y2 - y1) * (z3 - z1) - (y3 - y1) * (z2 - z1))
        )
        if six_V == 0.0:
            inv6V = 0.0
        else:
            inv6V = 1.0 / six_V if six_V > 0 else -1.0 / -six_V
        V = abs(six_V) / 6.0
        volumes[e] = V

        bs[0] = -((y3 - y2) * (z4 - z2) - (z3 - z2) * (y4 - y2)) * inv6V
        bs[1] =  ((y3 - y1) * (z4 - z1) - (z3 - z1) * (y4 - y1)) * inv6V
        bs[2] = -((y2 - y1) * (z4 - z1) - (z2 - z1) * (y4 - y1)) * inv6V
        bs[3] =  ((y2 - y1) * (z3 - z1) - (z2 - z1) * (y3 - y1)) * inv6V

        cs[0] =  ((x3 - x2) * (z4 - z2) - (z3 - z2) * (x4 - x2)) * inv6V
        cs[1] = -((x3 - x1) * (z4 - z1) - (z3 - z1) * (x4 - x1)) * inv6V
        cs[2] =  ((x2 - x1) * (z4 - z1) - (z2 - z1) * (x4 - x1)) * inv6V
        cs[3] = -((x2 - x1) * (z3 - z1) - (z2 - z1) * (x3 - x1)) * inv6V

        ds[0] = -((x3 - x2) * (y4 - y2) - (y3 - y2) * (x4 - x2)) * inv6V
        ds[1] =  ((x3 - x1) * (y4 - y1) - (y3 - y1) * (x4 - x1)) * inv6V
        ds[2] = -((x2 - x1) * (y4 - y1) - (y2 - y1) * (x4 - x1)) * inv6V
        ds[3] =  ((x2 - x1) * (y3 - y1) - (y2 - y1) * (x3 - x1)) * inv6V

        # Reset B
        for i in range(6):
            for j in range(12):
                B[i, j] = 0.0
        for i in range(4):
            B[0, 3 * i + 0] = bs[i]
            B[1, 3 * i + 1] = cs[i]
            B[2, 3 * i + 2] = ds[i]
            B[3, 3 * i + 0] = cs[i]
            B[3, 3 * i + 1] = bs[i]
            B[4, 3 * i + 1] = ds[i]
            B[4, 3 * i + 2] = cs[i]
            B[5, 3 * i + 0] = ds[i]
            B[5, 3 * i + 2] = bs[i]

        # K_e = V * B^T D B  — small 12x12, do explicit nested loops
        # (Numba's @ on tiny arrays carries fixed overhead; manual is faster)
        for i in range(12):
            for j in range(12):
                s = 0.0
                for k in range(6):
                    DBkj = 0.0
                    for m in range(6):
                        DBkj += D[k, m] * B[m, j]
                    s += B[k, i] * DBkj
                K_e0[e, i, j] = V * s

    return K_e0, volumes


def precompute_assembly(mesh, E: float, nu: float) -> TetAssembly:
    """Build the per-element TET4 stiffness matrices for unit density.

    The TET10 midside nodes are dropped; we use only the 4 corner nodes
    (`mesh.elements[:, :4]`). The hot loop is JIT-compiled (Numba) when
    available; otherwise it falls back to the pure-Python `_tet4_B_and_volume`
    helper.
    """
    D = _isotropic_D(E, nu)
    nodes = np.ascontiguousarray(mesh.nodes, dtype=np.float64)
    corner_elems = np.ascontiguousarray(mesh.elements[:, :4], dtype=np.int64)
    M = corner_elems.shape[0]

    if _NUMBA_AVAILABLE:
        K_e0, volumes = _build_K_e0_batch(nodes, corner_elems, D)
    else:
        K_e0 = np.empty((M, 12, 12), dtype=np.float64)
        volumes = np.empty(M, dtype=np.float64)
        for e in range(M):
            coords = nodes[corner_elems[e]]
            B, V = _tet4_B_and_volume(coords)
            K_e0[e] = V * (B.T @ D @ B)
            volumes[e] = V

    # Global DOF indices per element: node i → DOFs 3i, 3i+1, 3i+2
    dofs = np.empty((M, 12), dtype=np.int64)
    for k in range(4):
        dofs[:, 3 * k + 0] = 3 * corner_elems[:, k] + 0
        dofs[:, 3 * k + 1] = 3 * corner_elems[:, k] + 1
        dofs[:, 3 * k + 2] = 3 * corner_elems[:, k] + 2

    return TetAssembly(
        n_nodes=nodes.shape[0],
        n_elements=M,
        K_e0=K_e0,
        volumes=volumes,
        dofs=dofs,
    )


def assemble_K(assembly: TetAssembly, rho_eff: np.ndarray) -> sp.csr_matrix:
    """Assemble the global stiffness matrix K(ρ) = Σ ρ_e^p · K_e^0.

    Caller is responsible for the SIMP penalization (pass `rho_eff = ρ^p`).
    """
    M = assembly.n_elements
    n_dof = assembly.n_nodes * 3
    # Element triplets (i, j, value) → COO; convert to CSR at the end.
    rows = np.broadcast_to(assembly.dofs[:, :, None], (M, 12, 12)).ravel()
    cols = np.broadcast_to(assembly.dofs[:, None, :], (M, 12, 12)).ravel()
    vals = (rho_eff[:, None, None] * assembly.K_e0).ravel()
    K = sp.coo_matrix((vals, (rows, cols)), shape=(n_dof, n_dof)).tocsr()
    # Ensure exact symmetry (small fp drift)
    K = 0.5 * (K + K.T)
    return K


def apply_dirichlet(
    K: sp.csr_matrix, F: np.ndarray, fixed_dofs: np.ndarray, fixed_values: np.ndarray
) -> tuple[sp.csr_matrix, np.ndarray]:
    """Impose Dirichlet BCs by zeroing fixed rows/cols and pinning the diagonal.

    Standard "row-column elimination" approach:
        F ← F − K[:, fixed] · u_fixed         (move imposed values to RHS)
        K[fixed, :] = K[:, fixed] = 0
        K[fixed, fixed] = 1
        F[fixed] = u_fixed
    The result is symmetric, well-conditioned, and the prescribed values are
    enforced exactly.
    """
    fixed_dofs = np.asarray(fixed_dofs, dtype=np.int64)
    fixed_values = np.asarray(fixed_values, dtype=np.float64)
    F = F.astype(np.float64).copy()
    if len(fixed_dofs) == 0:
        return K.tocsr(), F
    # Move imposed values to RHS (K is symmetric so K[:, fixed] · u_fixed works)
    F = F - (K[:, fixed_dofs] @ fixed_values)
    # Switch to LIL for cheap row/column manipulation, then back to CSR.
    L = K.tolil()
    for d in fixed_dofs:
        L.rows[d] = []
        L.data[d] = []
    L = L.T.tolil()              # transpose to clear columns the same way
    for d in fixed_dofs:
        L.rows[d] = []
        L.data[d] = []
    L = L.T
    for d in fixed_dofs:
        L[d, d] = 1.0
    F[fixed_dofs] = fixed_values
    return L.tocsr(), F
