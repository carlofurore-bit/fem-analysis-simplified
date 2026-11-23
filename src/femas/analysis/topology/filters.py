"""Helmholtz density filter for SIMP topology optimization.

Naïve density-based SIMP produces checkerboard patterns and is mesh-dependent.
The standard fix (Bourdin 2001 / Bruns & Tortorelli 2001 / Lazarov & Sigmund
2011) is to filter the raw density field ρ to a smoothed ρ̃ before computing
element stiffness:

    (I − r² ∇²) ρ̃ = ρ           with ∇·(r²∇ρ̃)·n = 0 on ∂Ω

Discretized on the FE mesh this is a sparse SPD linear solve per SIMP step.
We assemble the Helmholtz operator once (it depends only on geometry, not on
ρ), factorize once, and reuse the factorization throughout the optimization.

`r` is the filter radius — typically ~1.5–3× the average element size. Larger
values produce smoother, less manufacturable shapes; smaller values flirt
with checkerboarding.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


@dataclass
class HelmholtzFilter:
    """Pre-factorised Helmholtz density filter.

    Apply via `filter.apply(rho_elem)` returning the smoothed `rho_tilde`.
    """

    r_min: float                      # filter radius (m)
    solver: spla.SuperLU              # one-shot factorization of (M + r² K_h)
    P_node_to_elem: sp.csr_matrix     # (n_elem, n_nodes) — averages node values onto elements
    P_elem_to_node: sp.csr_matrix     # (n_nodes, n_elem) — area-weighted spread

    def apply(self, rho_elem: np.ndarray) -> np.ndarray:
        # Spread element densities onto nodes (volume-weighted), filter, gather back.
        rho_node = self.P_elem_to_node @ rho_elem
        rho_tilde_node = self.solver.solve(rho_node)
        rho_tilde_elem = self.P_node_to_elem @ rho_tilde_node
        return rho_tilde_elem


def build_helmholtz_filter(assembly, mesh, r_min: float) -> HelmholtzFilter:
    """Assemble and factorize the Helmholtz filter operator once for the mesh.

    Build a *nodal* Helmholtz problem (so the discretization matches the
    elastic FE solve). For each TET4 element with volume V_e:
        M_e = (V_e / 20) · (1 + δ_ij)         (consistent mass)   — 4×4
        K_e = V_e · ∇N_i · ∇N_j               (Laplacian)           — 4×4
    Filter operator is `M + r² K`. Symmetric positive-definite ⇒ SuperLU.
    """
    nodes = mesh.nodes
    n_nodes = nodes.shape[0]
    corner_elems = np.asarray(mesh.elements[:, :4], dtype=np.int64)
    M_elem = corner_elems.shape[0]
    volumes = assembly.volumes

    # Consistent mass for linear tet, M_ij = (V/20)(1+δ_ij)
    M_local = np.full((4, 4), 1.0)
    np.fill_diagonal(M_local, 2.0)
    M_local *= 1.0 / 20.0

    # Laplacian K_ij = V · ∇N_i · ∇N_j; we need the gradients again.
    # Reuse the volumes from the assembly; recompute the gradient of N per elem.
    rows = []
    cols = []
    vals = []

    for e in range(M_elem):
        coords = nodes[corner_elems[e]]
        # Reuse the same closed-form derivative computation as in the elastic
        # assembler; we only need the (b, c, d) coefficients here.
        from femas.analysis.topology.assembler import _tet4_B_and_volume
        B, V = _tet4_B_and_volume(coords)
        # B's first three rows hold ∂N_i/∂x, ∂N_i/∂y, ∂N_i/∂z packed via the
        # 12-DOF layout. Reconstruct the 4 nodal gradients (3-vectors) by
        # picking the appropriate slots: row 0 columns (0, 3, 6, 9) are
        # ∂N_1/∂x ... ∂N_4/∂x.
        grads = np.zeros((4, 3))
        for i in range(4):
            grads[i, 0] = B[0, 3 * i + 0]
            grads[i, 1] = B[1, 3 * i + 1]
            grads[i, 2] = B[2, 3 * i + 2]
        K_local = V * (grads @ grads.T)                  # 4×4
        op_local = V * M_local + r_min ** 2 * K_local    # M + r²K
        elem_nodes = corner_elems[e]
        for i in range(4):
            for j in range(4):
                rows.append(elem_nodes[i])
                cols.append(elem_nodes[j])
                vals.append(op_local[i, j])

    H = sp.coo_matrix(
        (vals, (rows, cols)), shape=(n_nodes, n_nodes)
    ).tocsc()
    H = 0.5 * (H + H.T)
    solver = spla.splu(H)

    # Element ↔ node transfer: simple piecewise-constant average.
    # P_elem_to_node[n, e] = (V_e / 4) if n is a corner of e, else 0.
    rows_en = []
    cols_en = []
    vals_en = []
    for e in range(M_elem):
        for i in range(4):
            rows_en.append(corner_elems[e, i])
            cols_en.append(e)
            vals_en.append(volumes[e] / 4.0)
    P_elem_to_node = sp.coo_matrix(
        (vals_en, (rows_en, cols_en)), shape=(n_nodes, M_elem)
    ).tocsr()

    # P_node_to_elem averages a node-valued field back to the element.
    rows_ne = []
    cols_ne = []
    vals_ne = []
    for e in range(M_elem):
        for i in range(4):
            rows_ne.append(e)
            cols_ne.append(corner_elems[e, i])
            vals_ne.append(0.25)
    P_node_to_elem = sp.coo_matrix(
        (vals_ne, (rows_ne, cols_ne)), shape=(M_elem, n_nodes)
    ).tocsr()

    return HelmholtzFilter(
        r_min=r_min,
        solver=solver,
        P_node_to_elem=P_node_to_elem,
        P_elem_to_node=P_elem_to_node,
    )
