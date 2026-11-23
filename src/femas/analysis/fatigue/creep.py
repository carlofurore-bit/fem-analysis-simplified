"""Creep evaluators: Larson-Miller (rupture life) and Norton (steady-state strain rate).

Larson-Miller is a temperature-time correlation: at given (σ, T), look up
the rupture time t_r from a master curve. Larson-Miller scatter is genuinely
factor-2 to factor-3 in service — design conventions divide t_r by a margin
(typical 10x for ASME). We surface t_rupture as the raw point estimate; the UI
applies the design margin.

Norton's law gives steady-state (secondary) creep strain rate:
    ε̇_c = A · σⁿ · exp(-Q / (R·T))
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from femas.materials.isotropic import IsotropicMaterial

R_GAS = 8.314462618    # J / (mol · K)


@dataclass
class CreepResult:
    t_rupture_seconds: np.ndarray         # (N,) Larson-Miller rupture time
    t_rupture_hours: np.ndarray           # (N,) convenience
    creep_strain_rate: np.ndarray | None  # (N,) Norton steady-state rate, or None


def evaluate_creep(
    sigma: np.ndarray | float,
    T_K: float | np.ndarray,
    material: IsotropicMaterial,
) -> CreepResult:
    """Compute rupture time (Larson-Miller) and creep strain rate (Norton, if available).

    Parameters
    ----------
    sigma : (N,) or scalar — stress in Pa.
    T_K : scalar or (N,) — temperature in Kelvin.
    material : must carry `larson_miller`; Norton is optional.
    """
    if material.larson_miller is None:
        raise ValueError(
            f"Material '{material.name}' has no Larson-Miller parameters; "
            "creep evaluation requires C and the master curve."
        )

    sigma = np.atleast_1d(np.asarray(sigma, dtype=np.float64))
    if np.isscalar(T_K):
        T_arr = np.full_like(sigma, float(T_K))
    else:
        T_arr = np.atleast_1d(np.asarray(T_K, dtype=np.float64))
        if T_arr.shape != sigma.shape:
            raise ValueError(f"T shape {T_arr.shape} != sigma shape {sigma.shape}")

    t_rupture_s = material.larson_miller.t_rupture(sigma, T_arr)
    t_rupture_h = t_rupture_s / 3600.0

    creep_rate = None
    if material.norton is not None and None not in (material.norton.A, material.norton.n, material.norton.Q):
        A, n, Q = material.norton.A, material.norton.n, material.norton.Q
        # ε̇ = A σⁿ exp(-Q/RT). σ in Pa, Q in J/mol, T in K.
        creep_rate = A * np.power(sigma, n) * np.exp(-Q / (R_GAS * T_arr))

    return CreepResult(
        t_rupture_seconds=t_rupture_s,
        t_rupture_hours=t_rupture_h,
        creep_strain_rate=creep_rate,
    )
