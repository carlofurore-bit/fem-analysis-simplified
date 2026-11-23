"""SIMP density-based topology optimization (compliance minimization).

Solves the canonical SIMP problem:

    minimize     c(ρ) = u^T K(ρ̃) u                   (compliance)
    subject to   K(ρ̃) u = F
                 Σ ρ_e V_e ≤ V_f · V_total            (volume fraction)
                 ρ_min ≤ ρ_e ≤ 1

with element stiffness K_e = ρ̃_e^p K_e^0 (SIMP penalisation, p=3 typical),
density filter ρ̃ = H(ρ) (Helmholtz, see `filters.py`), and OC bisection update
on the Lagrange multiplier `lam` enforcing the volume constraint.

The implementation is in-process scipy.sparse rather than a CalculiX round-
trip — file I/O dominates SIMP iteration cost, and we need element-level
strain-energy access for the sensitivities anyway.

References:
    Sigmund 2001, "A 99 line topology optimization code written in MATLAB"
    Andreassen et al. 2011, "Efficient topology optimization in MATLAB
        using 88 lines of code"
    Lazarov & Sigmund 2011, "Filters in topology optimization based on
        Helmholtz-type differential equations"
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse.linalg as spla

from femas.analysis.topology.assembler import (
    TetAssembly,
    apply_dirichlet,
    assemble_K,
    precompute_assembly,
)
from femas.analysis.topology.filters import HelmholtzFilter, build_helmholtz_filter
from femas.materials.isotropic import IsotropicMaterial
from femas.mesh.mesh_data import MeshData


@dataclass
class SimpResult:
    rho: np.ndarray                      # (M,) final element densities (filtered)
    rho_raw: np.ndarray                  # (M,) the raw OC-updated field (unfiltered)
    compliance_history: list[float] = field(default_factory=list)
    volume_history: list[float] = field(default_factory=list)
    n_iterations: int = 0


@dataclass
class SimpInputs:
    """Inputs to the SIMP optimizer.

    `fixed_dofs` and `fixed_values` are arrays of global 0-based DOF indices
    and prescribed values (m). `forces` is a (n_dof,) right-hand-side vector
    (units of N) — the user is responsible for translating face/point loads
    into nodal forces (typical pattern: total F divided by # face nodes).

    `density_design_mask` (M,) bool: if given, only elements where True are
    candidates for optimization. Elements where False stay at ρ = 1 (forced
    solid — keep-in regions). Use it to enforce non-design ribs / mounting
    pads / etc. Defaults to all-True.
    """

    fixed_dofs: np.ndarray
    fixed_values: np.ndarray
    forces: np.ndarray
    volume_fraction: float = 0.5
    density_design_mask: np.ndarray | None = None
    p_penalty: float = 3.0
    rho_min: float = 1e-3
    filter_radius_m: float = 0.0     # 0 → use 1.5× mean element edge
    max_iterations: int = 200
    move_limit: float = 0.2
    convergence_tol: float = 0.01


def _per_element_compliance(K_e0: np.ndarray, u: np.ndarray, dofs: np.ndarray) -> np.ndarray:
    """Return c_e = u_e^T K_e^0 u_e for each element. Vectorised."""
    u_elem = u[dofs]                                      # (M, 12)
    Ke_u = np.einsum("eij,ej->ei", K_e0, u_elem)          # (M, 12)
    return np.einsum("ei,ei->e", u_elem, Ke_u)            # (M,)


def _oc_update(
    rho: np.ndarray,
    sensitivity: np.ndarray,
    volumes: np.ndarray,
    target_vol: float,
    rho_min: float,
    move: float,
    design_mask: np.ndarray,
) -> np.ndarray:
    """Optimality-Criteria update with bisection on the Lagrange multiplier.

    Returns the new ρ field after one OC step. Only elements in `design_mask`
    move; the others retain ρ = 1 (forced solid).
    """
    # B_e is the local "merit" — large where the element should densify
    eps = 1e-12
    rho_new = rho.copy()
    # Bisect lambda in a wide range that reliably brackets the target volume
    lam_lo = 1e-9
    lam_hi = 1e9
    for _ in range(60):
        lam = 0.5 * (lam_lo + lam_hi)
        be = -sensitivity / np.maximum(lam * volumes, eps)
        be = np.maximum(be, 0.0)
        rho_trial = rho * np.sqrt(be)
        # Apply move limits
        rho_trial = np.minimum(rho_trial, rho + move)
        rho_trial = np.maximum(rho_trial, rho - move)
        rho_trial = np.clip(rho_trial, rho_min, 1.0)
        rho_new[design_mask] = rho_trial[design_mask]
        # Non-design elements stay solid
        rho_new[~design_mask] = 1.0
        vol_now = float((rho_new * volumes).sum())
        if vol_now > target_vol:
            lam_lo = lam
        else:
            lam_hi = lam
        if (lam_hi - lam_lo) / lam_hi < 1e-6:
            break
    return rho_new


def run_simp(
    *,
    mesh: MeshData,
    material: IsotropicMaterial,
    inputs: SimpInputs,
    progress_cb=None,
) -> SimpResult:
    """Run SIMP topology optimization. Returns the optimized density field.

    `progress_cb(iter, compliance, volume_fraction)` is an optional callback
    fired once per iteration — useful for UI progress bars and animation.
    """
    assembly: TetAssembly = precompute_assembly(mesh, material.E, material.nu)
    if inputs.filter_radius_m <= 0:
        # Default: 1.5× mean element edge ≈ 1.5 × cubed-root(mean V)
        mean_V = float(assembly.volumes.mean())
        edge = mean_V ** (1.0 / 3.0)
        r_min = 1.5 * edge
    else:
        r_min = inputs.filter_radius_m

    hfilter: HelmholtzFilter = build_helmholtz_filter(assembly, mesh, r_min)
    M = assembly.n_elements
    V_total = assembly.total_volume()
    V_target = inputs.volume_fraction * V_total

    if inputs.density_design_mask is None:
        design_mask = np.ones(M, dtype=bool)
    else:
        design_mask = np.asarray(inputs.density_design_mask, dtype=bool)
        if design_mask.shape != (M,):
            raise ValueError(f"design_mask shape {design_mask.shape} != ({M},)")

    rho = np.full(M, inputs.volume_fraction, dtype=np.float64)
    # Forced-solid elements start at 1.0 (and stay there)
    rho[~design_mask] = 1.0

    compliance_history: list[float] = []
    volume_history: list[float] = []
    p = inputs.p_penalty

    for k in range(inputs.max_iterations):
        rho_tilde = hfilter.apply(rho)
        rho_tilde = np.clip(rho_tilde, inputs.rho_min, 1.0)
        rho_eff = rho_tilde ** p

        K = assemble_K(assembly, rho_eff)
        K, F = apply_dirichlet(K, inputs.forces, inputs.fixed_dofs, inputs.fixed_values)
        u = spla.spsolve(K.tocsc(), F)

        # Compliance & per-element strain energy on the FILTERED field
        c_e = _per_element_compliance(assembly.K_e0, u, assembly.dofs)
        compliance = float((rho_eff * c_e).sum())
        # Sensitivity ∂c/∂ρ̃_e = -p ρ̃^(p-1) c_e
        sens_filt = -p * (rho_tilde ** (p - 1)) * c_e
        # Chain rule through the (linear) filter: ∂c/∂ρ_e = H^T (sens_filt / volumes)·volumes
        # Helmholtz filter is symmetric (M + r²K is SPD), so its Jacobian equals itself.
        sens = hfilter.apply(sens_filt)

        rho_new = _oc_update(
            rho, sens, assembly.volumes, V_target,
            inputs.rho_min, inputs.move_limit, design_mask,
        )

        delta = float(np.max(np.abs(rho_new - rho)))
        rho = rho_new

        vol_frac = float((rho * assembly.volumes).sum() / V_total)
        compliance_history.append(compliance)
        volume_history.append(vol_frac)
        if progress_cb is not None:
            progress_cb(k + 1, compliance, vol_frac)

        if delta < inputs.convergence_tol and k > 5:
            break

    rho_final = hfilter.apply(rho)
    rho_final = np.clip(rho_final, inputs.rho_min, 1.0)
    rho_final[~design_mask] = 1.0

    return SimpResult(
        rho=rho_final,
        rho_raw=rho,
        compliance_history=compliance_history,
        volume_history=volume_history,
        n_iterations=len(compliance_history),
    )
