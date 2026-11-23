"""Thermal-fatigue evaluator: Coffin-Manson + Basquin total strain-life.

Δε / 2 = (σ_f' / E) · (2 N_f)^b  +  ε_f' · (2 N_f)^c

Given the strain amplitude, we invert for `N_f` per node via Newton iteration
on log(2 N_f). The function is monotonically decreasing in N_f, so convergence
is robust starting from the Basquin-only estimate.

v1 simplification: plastic strain is estimated, not solved through cyclic
plasticity. For a small ΔT cycle in a fully-constrained bar (the canonical
benchmark), Δε ≈ α · ΔT and feeding that here gives the right answer.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from femas.materials.isotropic import IsotropicMaterial


@dataclass
class ThermalFatigueResult:
    cycles_to_failure: np.ndarray         # (N,) N_f
    elastic_strain_amp: np.ndarray        # (N,) (σ_f'/E)(2N_f)^b
    plastic_strain_amp: np.ndarray        # (N,) ε_f' (2N_f)^c
    delta_strain: np.ndarray              # (N,) the Δε that was applied


def _solve_coffin_manson(
    delta_eps_half: float, sigma_f_prime: float, b: float, eps_f_prime: float, c: float, E: float
) -> float:
    """Solve Δε/2 = (σ_f'/E)(2N_f)^b + ε_f' (2N_f)^c for N_f.

    Closed-form is intractable; bisection over log(2N_f) is reliable since the
    RHS is strictly decreasing in N_f for negative b, c.
    """
    if delta_eps_half <= 0:
        return float("inf")

    target = delta_eps_half

    def rhs(log10_2Nf: float) -> float:
        twoNf = 10.0 ** log10_2Nf
        return (sigma_f_prime / E) * (twoNf ** b) + eps_f_prime * (twoNf ** c)

    # Bracket: at low N_f (high stress), RHS is large; at high N_f, RHS approaches 0.
    lo, hi = 0.0, 12.0   # 2N_f from 1 to 1e12
    f_lo = rhs(lo) - target
    f_hi = rhs(hi) - target
    if f_lo < 0:
        return 0.5    # below 1 cycle — failure on first half cycle
    if f_hi > 0:
        return float("inf")
    # Bisection
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        f_mid = rhs(mid) - target
        if f_mid > 0:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-9:
            break
    twoNf = 10.0 ** (0.5 * (lo + hi))
    return 0.5 * twoNf


def evaluate_coffin_manson(
    delta_strain: np.ndarray | float,
    material: IsotropicMaterial,
) -> ThermalFatigueResult:
    """Compute per-node thermal-fatigue life from a strain amplitude field.

    Parameters
    ----------
    delta_strain : (N,) or scalar — total strain range Δε (peak-to-peak).
    material : must carry `coffin_manson` parameters and `E`.
    """
    if material.coffin_manson is None:
        raise ValueError(
            f"Material '{material.name}' has no Coffin-Manson parameters; "
            "thermal fatigue requires σ_f', b, ε_f', c."
        )
    cm = material.coffin_manson
    if None in (cm.sigma_f_prime, cm.b, cm.eps_f_prime, cm.c):
        raise ValueError("Coffin-Manson parameters are incomplete (need σ_f', b, ε_f', c).")
    E = material.E
    if E <= 0:
        raise ValueError("Material E must be positive.")

    delta_strain = np.atleast_1d(np.asarray(delta_strain, dtype=np.float64))
    delta_eps_half = 0.5 * np.abs(delta_strain)

    Nf = np.empty_like(delta_eps_half)
    el_amp = np.empty_like(delta_eps_half)
    pl_amp = np.empty_like(delta_eps_half)

    sf, bb, ef, cc = cm.sigma_f_prime, cm.b, cm.eps_f_prime, cm.c

    for i, eh in enumerate(delta_eps_half.flat):
        n = _solve_coffin_manson(float(eh), sf, bb, ef, cc, E)
        Nf.flat[i] = n
        if np.isfinite(n) and n > 0:
            twoNf = 2.0 * n
            el_amp.flat[i] = (sf / E) * (twoNf ** bb)
            pl_amp.flat[i] = ef * (twoNf ** cc)
        else:
            el_amp.flat[i] = 0.0
            pl_amp.flat[i] = 0.0

    return ThermalFatigueResult(
        cycles_to_failure=Nf,
        elastic_strain_amp=el_amp,
        plastic_strain_amp=pl_amp,
        delta_strain=delta_strain,
    )


def constrained_thermal_strain(delta_T: float | np.ndarray, alpha: float) -> np.ndarray:
    """Approximate strain amplitude for a fully-constrained part undergoing ΔT.

    Δε = α · ΔT — the strain a free piece *would* have absorbed if unconstrained.
    For a 1-D fixed-fixed bar this is also the strain the constraint forces
    on the material when temperature changes, hence the "constrained" name.
    """
    return np.atleast_1d(np.asarray(alpha * np.asarray(delta_T, dtype=np.float64)))
