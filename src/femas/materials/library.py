"""Starter material library.

Values are typical handbook ranges; the user should replace with lot-specific
data when accuracy matters. Sources are cited per material.

References used widely below:
- Shigley's Mechanical Engineering Design, 10th/11th ed.
- ASM Metals Handbook Vol. 1 (Properties and Selection).
- MIL-HDBK-5 / MMPDS for aerospace alloys.
- ASME BPV Code Section II, Part D, for high-temperature creep + E(T).
- Eurocode 3 (steels) / Eurocode 9 (aluminium) for elevated-T design moduli.
- Manson, "Fatigue: A Complex Subject — Some Simple Approximations."

Temperature dependence
======================
Each material carries a linear knockdown coefficient for E and σ_y:

    E(T)       = E_ref * (1 + E_alpha_per_K       * (T - T_ref_K))
    sigma_y(T) = σ_y_ref * (1 + sigma_y_alpha_per_K * (T - T_ref_K))

Polymer materials additionally carry ``glass_transition_K`` — above Tg both
E and σ_y collapse by ``polymer_above_Tg_factor`` (default 0.1 = 10% of
glassy modulus, typical rubbery plateau ratio).

Coefficient sources per material:
- Steel:      E knockdown ≈ -3.5e-4 /K up to ~500 °C (ASME II-D Table TM-1).
- Aluminum:   E knockdown ≈ -7e-4 to -9e-4 /K (Eurocode 9 §3, MMPDS).
- Titanium:   E knockdown ≈ -3e-4 /K (ASM Vol. 1, Ti-6Al-4V).
- Copper:     E knockdown ≈ -3e-4 /K (ASM Vol. 1, OFHC).
- Polymers:   E knockdown ≈ -1e-3 to -2e-3 /K below Tg; collapse above Tg.

For yield strength, the knockdown is typically ~1.5× the E coefficient for
metals (yield drops faster than stiffness with rising T).
"""

from __future__ import annotations

from femas.materials.fatigue_data import (
    CoffinMansonParams,
    LarsonMillerParams,
    NortonParams,
    SNCurve,
)
from femas.materials.isotropic import IsotropicMaterial


def _builtin_materials() -> list[IsotropicMaterial]:
    out: list[IsotropicMaterial] = []

    # ---------- Low-carbon steel, AISI 1018 (common mild steel) ----------
    out.append(
        IsotropicMaterial(
            id="steel_1018",
            name="AISI 1018 (low-carbon steel)",
            category="steel",
            E=205e9,
            nu=0.29,
            rho=7870,
            sigma_y=370e6,
            sigma_u=440e6,
            alpha=11.7e-6,
            k_thermal=51.9,
            cp=486,
            # E(20→500°C): 205→172 GPa  →  α ≈ -3.4e-4 /K  (ASME II-D Table TM-1)
            E_alpha_per_K=-3.4e-4,
            # σ_y drops faster — typical 1.5× the E knockdown for mild steel
            sigma_y_alpha_per_K=-5.5e-4,
            sn_curve=SNCurve(
                # Approximate Basquin: σ_a = 0.9 σ_u at 1e3, endurance ≈ 0.5 σ_u at 1e6.
                N=[1e3, 1e6],
                sigma_a=[0.9 * 440e6, 0.5 * 440e6],
                endurance_limit=0.5 * 440e6,
                source="Shigley 11e Eq. 6-10/6-14 approx; lot-specific data preferred.",
            ),
            notes="Mild steel for general structural use.",
        )
    )

    # ---------- AISI 1045 (medium-carbon, common machinery steel) ----------
    out.append(
        IsotropicMaterial(
            id="steel_1045",
            name="AISI 1045 (medium-carbon steel)",
            category="steel",
            E=205e9,
            nu=0.29,
            rho=7850,
            sigma_y=530e6,
            sigma_u=625e6,
            alpha=11.5e-6,
            k_thermal=49.8,
            cp=486,
            E_alpha_per_K=-3.4e-4,       # ASME II-D, carbon-steel family
            sigma_y_alpha_per_K=-5.0e-4,
            sn_curve=SNCurve(
                N=[1e3, 1e6],
                sigma_a=[0.9 * 625e6, 0.5 * 625e6],
                endurance_limit=0.5 * 625e6,
                source="Shigley 11e Eq. 6-10/6-14 approx.",
            ),
            coffin_manson=CoffinMansonParams(
                sigma_f_prime=948e6,
                b=-0.092,
                eps_f_prime=0.26,
                c=-0.445,
                source="SAE J1099 / ASM Atlas of Stress-Strain Curves.",
            ),
        )
    )

    # ---------- AISI 4340 (high-strength alloy steel, normalized) ----------
    out.append(
        IsotropicMaterial(
            id="steel_4340",
            name="AISI 4340 (alloy steel, normalized)",
            category="steel",
            E=205e9,
            nu=0.29,
            rho=7850,
            sigma_y=470e6,
            sigma_u=745e6,
            alpha=12.3e-6,
            k_thermal=44.5,
            cp=475,
            E_alpha_per_K=-3.0e-4,       # Alloy steels slightly less than carbon (ASME II-D)
            sigma_y_alpha_per_K=-4.5e-4,
            sn_curve=SNCurve(
                N=[1e3, 1e6],
                sigma_a=[0.9 * 745e6, 0.5 * 745e6],
                endurance_limit=0.5 * 745e6,
                source="Shigley 11e approximation.",
            ),
            coffin_manson=CoffinMansonParams(
                sigma_f_prime=1879e6,
                b=-0.0859,
                eps_f_prime=0.640,
                c=-0.636,
                source="SAE J1099, AISI 4340 normalized.",
            ),
        )
    )

    # ---------- ASTM A335 P22 (2.25Cr-1Mo, high-temperature piping) ----------
    out.append(
        IsotropicMaterial(
            id="steel_p22",
            name="ASTM A335 Grade P22 (2.25Cr-1Mo)",
            category="steel",
            E=200e9,
            nu=0.30,
            rho=7860,
            sigma_y=205e6,
            sigma_u=415e6,
            alpha=12.5e-6,
            k_thermal=37.0,
            cp=480,
            # High-T piping steel — E knockdown by ~30% at 540 °C (ASME II-D)
            E_alpha_per_K=-5.5e-4,
            sigma_y_alpha_per_K=-7.0e-4,
            larson_miller=LarsonMillerParams(
                C=20.0,
                # Master curve: (LMP, log10 σ[Pa]) approximated from ASME II-D allowables.
                # σ at LMP=18000 ≈ 200 MPa; σ at LMP=22000 ≈ 50 MPa.
                LMP=[16000, 18000, 20000, 22000, 24000],
                log10_sigma=[8.48, 8.30, 8.00, 7.70, 7.30],
                source="Approximate digitization of ASME II-D Fig. 1A-stress-rupture, P22.",
            ),
            norton=NortonParams(
                A=2.0e-29,
                n=5.0,
                Q=290e3,
                source="Typical 2.25Cr-1Mo, secondary creep; ASM Vol. 1.",
            ),
            notes="High-temperature service; verify with code allowables for design.",
        )
    )

    # ---------- Aluminum 6061-T6 ----------
    out.append(
        IsotropicMaterial(
            id="al_6061_t6",
            name="Aluminum 6061-T6",
            category="aluminum",
            E=68.9e9,
            nu=0.33,
            rho=2700,
            sigma_y=276e6,
            sigma_u=310e6,
            alpha=23.6e-6,
            k_thermal=167,
            cp=896,
            # Eurocode 9 §3: 6061 E drops ~30% from 20→200 °C
            E_alpha_per_K=-8.5e-4,
            sigma_y_alpha_per_K=-1.5e-3,    # yield drops dramatically — T6 over-aging
            sn_curve=SNCurve(
                # Aluminum has no true endurance limit — use 5e8 cycles fatigue strength.
                N=[1e3, 1e6, 5e8],
                sigma_a=[0.9 * 310e6, 96.5e6, 96.5e6],
                endurance_limit=None,
                source="MMPDS / MIL-HDBK-5; rotating-beam fatigue strength at 5e8 ≈ 96.5 MPa.",
            ),
            coffin_manson=CoffinMansonParams(
                sigma_f_prime=614e6,
                b=-0.0806,
                eps_f_prime=1.84,
                c=-0.853,
                source="SAE J1099 / Tucker & Bussa.",
            ),
        )
    )

    # ---------- Aluminum 7075-T6 (high-strength aerospace) ----------
    out.append(
        IsotropicMaterial(
            id="al_7075_t6",
            name="Aluminum 7075-T6",
            category="aluminum",
            E=71.7e9,
            nu=0.33,
            rho=2810,
            sigma_y=503e6,
            sigma_u=572e6,
            alpha=23.4e-6,
            k_thermal=130,
            cp=960,
            E_alpha_per_K=-8.0e-4,          # similar trend to 6061 — Eurocode 9
            sigma_y_alpha_per_K=-1.5e-3,
            sn_curve=SNCurve(
                N=[1e3, 1e6, 5e8],
                sigma_a=[0.9 * 572e6, 159e6, 159e6],
                source="MMPDS; 7075-T6 fatigue strength at 5e8 ≈ 159 MPa.",
            ),
        )
    )

    # ---------- Ti-6Al-4V (Grade 5) ----------
    out.append(
        IsotropicMaterial(
            id="ti_6al4v",
            name="Ti-6Al-4V (Grade 5, annealed)",
            category="titanium",
            E=113.8e9,
            nu=0.342,
            rho=4430,
            sigma_y=880e6,
            sigma_u=950e6,
            alpha=8.6e-6,
            k_thermal=6.7,
            cp=526,
            E_alpha_per_K=-3.0e-4,          # ASM Vol. 1, Ti-6Al-4V
            sigma_y_alpha_per_K=-4.0e-4,
            sn_curve=SNCurve(
                N=[1e3, 1e7],
                sigma_a=[0.9 * 950e6, 510e6],
                endurance_limit=510e6,
                source="ASM Aerospace Specification Metals; smooth-bar rotating beam.",
            ),
        )
    )

    # ---------- OFHC Copper, annealed ----------
    out.append(
        IsotropicMaterial(
            id="cu_annealed",
            name="Copper OFHC (annealed)",
            category="copper",
            E=110e9,
            nu=0.34,
            rho=8960,
            sigma_y=70e6,
            sigma_u=220e6,
            alpha=16.5e-6,
            k_thermal=401,
            cp=385,
            E_alpha_per_K=-3.5e-4,          # ASM Vol. 1, OFHC copper
            sigma_y_alpha_per_K=-1.0e-3,    # work-softening with T
            coffin_manson=CoffinMansonParams(
                sigma_f_prime=550e6,
                b=-0.12,
                eps_f_prime=0.46,
                c=-0.55,
                source="Manson approximation for annealed FCC metals.",
            ),
        )
    )

    # ---------- Polymers (no fatigue data — declare None and let UI warn) ----------
    out.append(
        IsotropicMaterial(
            id="pa12",
            name="PA12 (Nylon 12, SLS / MJF)",
            category="polymer",
            E=1.8e9,
            nu=0.39,
            rho=1010,
            sigma_y=50e6,
            sigma_u=50e6,
            alpha=90e-6,
            k_thermal=0.25,
            cp=1700,
            E_alpha_per_K=-1.5e-3,          # ~30% drop 20→200°C; soft above Tg
            sigma_y_alpha_per_K=-2.0e-3,
            glass_transition_K=323.15,      # Tg ≈ 50°C
            melting_temperature_K=451.15,   # Tm ≈ 178°C (PA12 semi-crystalline)
            polymer_above_Tg_factor=0.1,
            notes="Fatigue/creep curves vary widely with print parameters; not provided.",
        )
    )
    out.append(
        IsotropicMaterial(
            id="pla",
            name="PLA (FDM, generic)",
            category="polymer",
            E=3.5e9,
            nu=0.36,
            rho=1240,
            sigma_y=60e6,
            sigma_u=65e6,
            alpha=41e-6,
            k_thermal=0.13,
            cp=1800,
            E_alpha_per_K=-2.0e-3,          # PLA softens noticeably approaching Tg
            sigma_y_alpha_per_K=-2.5e-3,
            glass_transition_K=333.15,      # Tg ≈ 60°C — above this, PLA collapses
            melting_temperature_K=433.15,   # Tm ≈ 160°C (PLA semi-crystalline)
            polymer_above_Tg_factor=0.05,   # PLA rubbery plateau very low — ~5%
            notes="Properties depend strongly on print orientation and infill. "
                  "Above Tm=160°C the polymer is melted; static FEM rejects the run.",
        )
    )
    out.append(
        IsotropicMaterial(
            id="abs",
            name="ABS (FDM, generic)",
            category="polymer",
            E=2.3e9,
            nu=0.35,
            rho=1050,
            sigma_y=40e6,
            sigma_u=50e6,
            alpha=90e-6,
            k_thermal=0.17,
            cp=1500,
            E_alpha_per_K=-1.5e-3,
            sigma_y_alpha_per_K=-2.0e-3,
            glass_transition_K=378.15,      # Tg ≈ 105°C
            # ABS is amorphous — no true Tm; we use the thermal-decomposition
            # temperature (~250°C) as the upper limit for the elastic model.
            melting_temperature_K=523.15,
            polymer_above_Tg_factor=0.1,
        )
    )

    return out


class MaterialLibrary:
    """In-memory material lookup; user-defined materials can be added at runtime."""

    def __init__(self) -> None:
        self._by_id: dict[str, IsotropicMaterial] = {}
        for m in _builtin_materials():
            self._by_id[m.id] = m

    def all(self) -> list[IsotropicMaterial]:
        return list(self._by_id.values())

    def get(self, id_: str) -> IsotropicMaterial | None:
        return self._by_id.get(id_)

    def add(self, mat: IsotropicMaterial) -> None:
        self._by_id[mat.id] = mat

    def by_category(self, category: str) -> list[IsotropicMaterial]:
        return [m for m in self._by_id.values() if m.category == category]
