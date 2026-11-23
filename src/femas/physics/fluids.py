"""Fluid model for the CFD-lite panel solver.

A `Fluid` carries the properties relevant to incompressible potential-flow
analysis (density and viscosity for Reynolds reporting) plus the free-stream
velocity vector that drives the BC. The user can pick a preset or edit each
field manually.

All values SI: density in kg/m³, dynamic viscosity in Pa·s, velocity in m/s.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Fluid:
    name: str = "air"
    density_kg_m3: float = 1.225
    dynamic_viscosity_pa_s: float = 1.81e-5
    free_stream_velocity_m_s: tuple[float, float, float] = (10.0, 0.0, 0.0)
    user_Cd: float | None = None      # None → estimate from frontal area & shape
    # Optional inlet circle (just for streamline seeding visualisation).
    inlet_center_m: tuple[float, float, float] | None = None
    inlet_radius_m: float = 0.0


# --- Presets --------------------------------------------------------

PRESETS: dict[str, Fluid] = {
    "air_20C": Fluid(
        name="Air @ 20 °C",
        density_kg_m3=1.204,
        dynamic_viscosity_pa_s=1.825e-5,
    ),
    "water_20C": Fluid(
        name="Water @ 20 °C",
        density_kg_m3=998.2,
        dynamic_viscosity_pa_s=1.002e-3,
    ),
    "oil_sae30_40C": Fluid(
        name="Oil SAE 30 @ 40 °C",
        density_kg_m3=875.0,
        dynamic_viscosity_pa_s=0.230,
    ),
    "nitrogen_20C": Fluid(
        name="Nitrogen @ 20 °C",
        density_kg_m3=1.165,
        dynamic_viscosity_pa_s=1.76e-5,
    ),
}


# Typical Cd for common shapes (frontal-area formulation, Re ≳ 10⁴).
# These are honest reference values; the user can override per-run.
SHAPE_CD: dict[str, float] = {
    "sphere": 0.47,
    "cube_face_on": 1.05,
    "long_cylinder_cross_flow": 0.82,
    "flat_plate_normal": 1.28,
    "streamlined_body": 0.04,
    "generic": 0.7,           # conservative default for arbitrary geometry
}
