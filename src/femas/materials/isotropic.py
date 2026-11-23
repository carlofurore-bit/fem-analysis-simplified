"""Isotropic material container.

All values SI. Fatigue / creep parameters are optional; analysis modules check
and surface a UI message rather than substituting zero.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from uuid import uuid4

from femas.materials.fatigue_data import (
    CoffinMansonParams,
    LarsonMillerParams,
    NortonParams,
    SNCurve,
)


def _new_id() -> str:
    return uuid4().hex[:12]


@dataclass
class IsotropicMaterial:
    """Linear elastic isotropic material.

    Room-temperature reference properties at ``T_ref_K`` (default 293.15 K = 20 °C).
    Temperature dependence is modelled with linear knockdown coefficients:

        E(T)      = E      * max(0, 1 + E_alpha_per_K       * (T - T_ref_K))
        sigma_y(T)= sigma_y* max(0, 1 + sigma_y_alpha_per_K * (T - T_ref_K))

    For polymers ``glass_transition_K`` triggers a steep additional drop above
    Tg (we collapse E to ``polymer_above_Tg_factor`` × E(Tg) for T > Tg).

    Coefficients are taken from standard engineering references (ASME Section
    II-D for steels, Eurocode 9 for aluminium, ASM Handbook elsewhere). All
    values must be non-positive (E and yield drop with temperature). A
    coefficient of 0 means "temperature-independent in v1" — set explicitly
    by the material entry in the library.
    """

    id: str = field(default_factory=_new_id)
    name: str = ""
    category: str = ""                            # "steel" | "aluminum" | "titanium" | "copper" | "polymer" | "other"

    # Mechanical (required for static FEM) — reference values at T_ref_K
    E: float = 0.0                                # Young's modulus, Pa
    nu: float = 0.0                               # Poisson's ratio
    rho: float = 0.0                              # density, kg/m^3
    sigma_y: float | None = None                  # yield, Pa
    sigma_u: float | None = None                  # UTS, Pa

    # Reference temperature for the mechanical properties above (K)
    T_ref_K: float = 293.15

    # Linear knockdown coefficients (1/K). Typically NEGATIVE: properties
    # decrease with rising T. 0.0 = temperature-independent (v1 default for
    # backward compatibility).
    E_alpha_per_K: float = 0.0
    sigma_y_alpha_per_K: float = 0.0

    # Glass-transition behaviour for polymers (Tg in K, optional).
    glass_transition_K: float | None = None
    # Multiplicative factor applied to E above Tg (typical: 0.05–0.15 — polymer
    # rubbery plateau modulus is ~5-15% of glassy modulus).
    polymer_above_Tg_factor: float = 0.1
    # Melting temperature in K (optional, polymers only). Above Tm the
    # material is a viscous liquid; static FEM is not meaningful, so
    # at_temperature() raises ValueError. For amorphous polymers (e.g. ABS)
    # this can be set to the thermal-decomposition temperature instead.
    melting_temperature_K: float | None = None

    # Thermal (required for thermal-fatigue and creep analyses)
    alpha: float | None = None                    # CTE, 1/K
    k_thermal: float | None = None                # conductivity, W/(m·K)
    cp: float | None = None                       # specific heat, J/(kg·K)

    # Fatigue / creep (optional; analyses will warn if missing)
    sn_curve: SNCurve | None = None
    coffin_manson: CoffinMansonParams | None = None
    norton: NortonParams | None = None
    larson_miller: LarsonMillerParams | None = None

    notes: str = ""

    # ---- temperature-adjusted property accessors -------------------

    def E_at(self, T_K: float | None) -> float:
        """Effective Young's modulus at temperature T_K (Kelvin).

        If ``T_K`` is None, returns ``self.E`` unchanged. Otherwise applies the
        linear knockdown `E * (1 + alpha * (T - T_ref))` and, for polymers
        with `glass_transition_K`, drops further above Tg by the rubbery-
        plateau factor.

        Raises ``ValueError`` if ``T_K`` is at or above ``melting_temperature_K``
        — above Tm the material is a viscous liquid and static FEM has no
        meaning (an "elastic" displacement at 250 °C in a polymer that melts
        at 160 °C is nonsense).

        For T_K below Tm but above Tg, returns the rubbery-plateau modulus.
        Floored at 1% of the reference E for numerical safety.
        """
        if T_K is None:
            return float(self.E)
        if (
            self.melting_temperature_K is not None
            and float(T_K) >= float(self.melting_temperature_K)
        ):
            Tm_C = float(self.melting_temperature_K) - 273.15
            T_C = float(T_K) - 273.15
            raise ValueError(
                f"Temperature {T_C:+.1f} °C is at/above the melting point "
                f"of '{self.name}' (Tm = {Tm_C:.1f} °C). The polymer is a "
                f"viscous liquid in this regime; linear-static FEM is not "
                f"meaningful. Reduce the operating temperature below Tm "
                f"(ideally below the glass transition Tg) for an elastic "
                f"solve, or switch to a thermal/viscoelastic analysis."
            )
        dT = float(T_K) - float(self.T_ref_K)
        E_eff = float(self.E) * (1.0 + float(self.E_alpha_per_K) * dT)
        # Polymer glass-transition collapse
        if self.glass_transition_K is not None and T_K >= float(self.glass_transition_K):
            E_eff *= float(self.polymer_above_Tg_factor)
        # Floor at 1% of reference to avoid division-by-zero downstream
        return max(E_eff, 0.01 * float(self.E))

    def sigma_y_at(self, T_K: float | None) -> float | None:
        """Effective yield strength at T_K. Returns None if no sigma_y is set."""
        if self.sigma_y is None or T_K is None:
            return self.sigma_y
        dT = float(T_K) - float(self.T_ref_K)
        sy = float(self.sigma_y) * (1.0 + float(self.sigma_y_alpha_per_K) * dT)
        if self.glass_transition_K is not None and T_K >= float(self.glass_transition_K):
            sy *= float(self.polymer_above_Tg_factor)
        return max(sy, 0.01 * float(self.sigma_y))

    def at_temperature(self, T_K: float | None) -> "IsotropicMaterial":
        """Return a NEW material instance with E and sigma_y adjusted to T_K.

        Other fields (nu, rho, alpha, fatigue data) are copied through
        unchanged. Use this before passing the material to the solver when
        the load case has a non-room temperature set.
        """
        if T_K is None:
            return self
        return IsotropicMaterial(
            id=self.id,
            name=self.name,
            category=self.category,
            E=self.E_at(T_K),
            nu=self.nu,
            rho=self.rho,
            sigma_y=self.sigma_y_at(T_K),
            sigma_u=self.sigma_u,
            T_ref_K=float(T_K),                   # the returned material is "at" T_K
            E_alpha_per_K=0.0,                    # already applied; downstream code
            sigma_y_alpha_per_K=0.0,              # shouldn't re-apply
            glass_transition_K=self.glass_transition_K,
            polymer_above_Tg_factor=self.polymer_above_Tg_factor,
            melting_temperature_K=self.melting_temperature_K,
            alpha=self.alpha,
            k_thermal=self.k_thermal,
            cp=self.cp,
            sn_curve=self.sn_curve,
            coffin_manson=self.coffin_manson,
            norton=self.norton,
            larson_miller=self.larson_miller,
            notes=self.notes,
        )
