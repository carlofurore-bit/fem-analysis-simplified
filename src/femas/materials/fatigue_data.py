"""Fatigue, creep, and thermal-fatigue parameter containers.

All units SI. Where a parameter is unknown for a given material, leave it None;
analysis modules must check and surface a UI message rather than substitute zero.

References cited per-class. Numbers are typical handbook values; the user should
edit them for their specific lot / heat treatment when accuracy matters.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class SNCurve:
    """Constant-amplitude, fully-reversed (R = -1) S-N curve.

    Stored as log-log knots: cycles `N` and corresponding stress amplitude `sigma_a`.
    Interpolation in `evaluate` is linear in (log N, log σ).
    """

    N: list[float] = field(default_factory=list)               # cycles
    sigma_a: list[float] = field(default_factory=list)         # Pa
    endurance_limit: float | None = None                       # Pa, for ferrous; None means power-law extrapolation
    source: str = ""                                           # citation

    def evaluate(self, N_query: float | np.ndarray) -> np.ndarray:
        """Return σ_a for a given cycle count."""
        if not self.N:
            raise ValueError("S-N curve has no data")
        logN_curve = np.log10(np.asarray(self.N))
        logS_curve = np.log10(np.asarray(self.sigma_a))
        logN_q = np.log10(np.atleast_1d(np.asarray(N_query, dtype=float)))
        logS_q = np.interp(logN_q, logN_curve, logS_curve)
        out = np.power(10.0, logS_q)
        if self.endurance_limit is not None:
            out = np.maximum(out, self.endurance_limit)
        return out

    def cycles_for(self, sigma_a_query: float | np.ndarray) -> np.ndarray:
        """Inverse: given σ_a, return cycles to failure (N_f)."""
        if not self.N:
            raise ValueError("S-N curve has no data")
        # Interpolate in log-log on the inverse axis.
        # Sort so sigma is monotonic if the curve is well-formed (it should be, decreasing in σ).
        order = np.argsort(self.sigma_a)
        logS_curve = np.log10(np.asarray(self.sigma_a))[order]
        logN_curve = np.log10(np.asarray(self.N))[order]
        logS_q = np.log10(np.atleast_1d(np.asarray(sigma_a_query, dtype=float)))
        logN_q = np.interp(logS_q, logS_curve, logN_curve)
        return np.power(10.0, logN_q)


@dataclass
class CoffinMansonParams:
    """Coffin-Manson + Basquin total strain-life parameters.

    Δε / 2 = (σ_f' / E) (2 N_f)^b + ε_f' (2 N_f)^c
    """

    sigma_f_prime: float | None = None    # Pa, fatigue strength coefficient
    b: float | None = None                # fatigue strength exponent (negative)
    eps_f_prime: float | None = None      # fatigue ductility coefficient (dimensionless)
    c: float | None = None                # fatigue ductility exponent (negative)
    source: str = ""


@dataclass
class NortonParams:
    """Steady-state (secondary) creep, Norton power law.

    ε̇_c = A · σⁿ · exp(-Q / (R T))
    """

    A: float | None = None                # 1/(Pa^n · s)
    n: float | None = None                # stress exponent
    Q: float | None = None                # J/mol, activation energy
    source: str = ""


@dataclass
class LarsonMillerParams:
    """Larson-Miller rupture-time correlation.

    LMP = T · (C + log10 t_r)   with t_r in hours, T in K, log base 10.
    Master curve given as (LMP, log10 σ) knots; interpolation linear.
    """

    C: float | None = None
    LMP: list[float] = field(default_factory=list)         # knots
    log10_sigma: list[float] = field(default_factory=list) # Pa, log10
    source: str = ""

    def t_rupture(self, sigma_Pa: float | np.ndarray, T_K: float | np.ndarray) -> np.ndarray:
        """Return rupture time in seconds for given stress and temperature."""
        if self.C is None or not self.LMP:
            raise ValueError("Larson-Miller parameters incomplete")
        sigma = np.atleast_1d(np.asarray(sigma_Pa, dtype=float))
        T = np.atleast_1d(np.asarray(T_K, dtype=float))
        # invert master curve: LMP given log10 σ
        order = np.argsort(self.log10_sigma)
        logS = np.asarray(self.log10_sigma)[order]
        LMP_arr = np.asarray(self.LMP)[order]
        LMP_q = np.interp(np.log10(sigma), logS, LMP_arr)
        log10_t_hours = LMP_q / T - self.C
        t_hours = np.power(10.0, log10_t_hours)
        return t_hours * 3600.0
