"""Classic S-N (high-cycle) fatigue evaluator.

Constant-amplitude loading. Inputs are per-node stress amplitude `σ_a` and mean
`σ_m` (both Pa). The mean-stress correction maps `(σ_a, σ_m)` to an equivalent
fully-reversed amplitude `σ_a_eq`; that goes into the S-N curve to produce
cycles-to-failure `N_f` and a safety factor against a chosen design life.

Conventions:
- v1 default for multi-axial states: signed von Mises, signed by the algebraically
  most-negative principal stress. This is the cheapest workable choice; a
  critical-plane method (Findley, Brown-Miller) is a v2 polish.
- Mean stress correction with COMPRESSIVE mean (σ_m < 0): we clamp `σ_m ≥ 0`
  by default. Compressive mean is benign for crack initiation, but Goodman /
  Gerber formulas would *extend* life unrealistically — clamp to be safe.
- For pressures approaching the ultimate / yield (σ_m → σ_u for Goodman), the
  correction blows up; we clip `σ_a_eq` to a large finite value (1e15 Pa) and
  return `N_f` near zero, never NaN.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from femas.materials.isotropic import IsotropicMaterial

CorrectionMethod = Literal["none", "goodman", "soderberg", "gerber"]

_LARGE = 1e15   # cap on σ_a_eq when correction blows up


@dataclass
class SNResult:
    sigma_a_equivalent: np.ndarray     # (N,) Pa, fully-reversed equivalent
    cycles_to_failure: np.ndarray      # (N,) N_f
    damage_per_cycle: np.ndarray       # (N,) 1 / N_f
    safety_factor: np.ndarray          # (N,) allowable_at_design_N / σ_a_equivalent
    infinite_life: np.ndarray          # (N,) bool
    correction: str


def signed_von_mises(stress_tensor_voigt: np.ndarray) -> np.ndarray:
    """Compute signed von Mises stress from a Voigt-form stress tensor field.

    Sign is taken from the algebraically most-negative principal stress
    (compressive states show negative).

    Parameters
    ----------
    stress_tensor_voigt : (N, 6) float
        Voigt order: (σxx, σyy, σzz, σxy, σyz, σxz).
    """
    S = stress_tensor_voigt
    sxx, syy, szz, sxy, syz, szx = (S[:, i] for i in range(6))
    vm = np.sqrt(
        0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2)
        + 3.0 * (sxy * sxy + syz * syz + szx * szx)
    )
    # Build full 3x3 tensors and take the smallest principal stress per node
    # (vectorised eigvalsh on a stack of symmetric 3x3 matrices)
    n = S.shape[0]
    full = np.empty((n, 3, 3), dtype=S.dtype)
    full[:, 0, 0] = sxx; full[:, 1, 1] = syy; full[:, 2, 2] = szz
    full[:, 0, 1] = sxy; full[:, 1, 0] = sxy
    full[:, 1, 2] = syz; full[:, 2, 1] = syz
    full[:, 0, 2] = szx; full[:, 2, 0] = szx
    eigvals = np.linalg.eigvalsh(full)   # ascending — eigvals[:, 0] is the smallest
    sign = np.where(np.abs(eigvals[:, 0]) > np.abs(eigvals[:, 2]), -1.0, 1.0)
    return sign * vm


def _apply_correction(
    sigma_a: np.ndarray,
    sigma_m: np.ndarray,
    sigma_u: float | None,
    sigma_y: float | None,
    method: CorrectionMethod,
) -> np.ndarray:
    """Map (σ_a, σ_m) → equivalent fully-reversed amplitude σ_a_eq."""
    if method == "none":
        return np.abs(sigma_a)

    # Clamp compressive mean to zero — extending life on compression is unsafe.
    sm = np.maximum(sigma_m, 0.0)

    sa = np.abs(sigma_a)
    if method == "goodman":
        if sigma_u is None or sigma_u <= 0:
            raise ValueError("Goodman correction requires σ_u > 0")
        denom = 1.0 - sm / sigma_u
    elif method == "soderberg":
        if sigma_y is None or sigma_y <= 0:
            raise ValueError("Soderberg correction requires σ_y > 0")
        denom = 1.0 - sm / sigma_y
    elif method == "gerber":
        if sigma_u is None or sigma_u <= 0:
            raise ValueError("Gerber correction requires σ_u > 0")
        denom = 1.0 - (sm / sigma_u) ** 2
    else:
        raise ValueError(f"Unknown correction method: {method}")

    # Clip the denominator away from zero so we never divide by a value that
    # would wrap to negative or infinity.
    denom = np.clip(denom, 1e-9, None)
    out = sa / denom
    return np.minimum(out, _LARGE)


def evaluate_sn(
    sigma_a: np.ndarray,
    sigma_m: np.ndarray | float,
    material: IsotropicMaterial,
    *,
    correction: CorrectionMethod = "goodman",
    design_N: float = 1e6,
) -> SNResult:
    """Per-node S-N fatigue evaluation.

    Parameters
    ----------
    sigma_a : (N,) float, Pa — stress amplitude (one half of σ_max-σ_min cycle).
    sigma_m : (N,) float or scalar, Pa — mean stress.
    material : IsotropicMaterial — must carry an `sn_curve`; σ_u / σ_y required
        depending on the correction method.
    correction : "goodman" | "soderberg" | "gerber" | "none".
    design_N : design cycle count for safety factor calculation.
    """
    if material.sn_curve is None:
        raise ValueError(
            f"Material '{material.name}' has no S-N curve; cannot run classic fatigue."
        )

    sigma_a = np.asarray(sigma_a, dtype=np.float64)
    if np.isscalar(sigma_m):
        sigma_m = np.full_like(sigma_a, float(sigma_m))
    else:
        sigma_m = np.asarray(sigma_m, dtype=np.float64)
        if sigma_m.shape != sigma_a.shape:
            raise ValueError(
                f"sigma_m shape {sigma_m.shape} != sigma_a shape {sigma_a.shape}"
            )

    sigma_a_eq = _apply_correction(
        sigma_a, sigma_m, material.sigma_u, material.sigma_y, correction
    )

    # Cycles to failure from the S-N curve. Inverse interpolation in log-log.
    cycles = material.sn_curve.cycles_for(sigma_a_eq)

    # Cap cycles_to_failure at the curve's last knot when σ_a_eq is below the
    # endurance limit (numpy.interp clamps at the boundaries — this gives 'infinite life').
    inf_life = np.zeros_like(sigma_a_eq, dtype=bool)
    if material.sn_curve.endurance_limit is not None:
        # Treat values at or below the endurance limit as infinite-life (≤, not <).
        inf_life = sigma_a_eq <= material.sn_curve.endurance_limit
        cycles = np.where(inf_life, np.inf, cycles)

    damage = np.where(np.isfinite(cycles) & (cycles > 0), 1.0 / cycles, 0.0)

    # Safety factor: how much margin in stress amplitude versus what would be
    # allowable at the design life.
    sigma_allowable_design = float(np.asarray(material.sn_curve.evaluate(design_N)).item())
    safety_factor = np.where(
        sigma_a_eq > 0, sigma_allowable_design / sigma_a_eq, np.inf
    )

    return SNResult(
        sigma_a_equivalent=sigma_a_eq,
        cycles_to_failure=cycles,
        damage_per_cycle=damage,
        safety_factor=safety_factor,
        infinite_life=inf_life,
        correction=correction,
    )
