"""B8 — Cantilever first natural frequency.

Geometry: same 100 × 10 × 10 mm steel cantilever as B1.
Material: E = 210 GPa, ρ = 7850 kg/m³, ν = 0.3.

Closed form (Euler-Bernoulli, bending in z about y-axis, square cross-section):
    f_n = (β_n L)² / (2π) · sqrt(EI / (ρ A L⁴))
    β₁ L = 1.875104  (first mode)
For our numbers:
    I = h⁴/12 = 0.01⁴/12 = 8.333e-10 m⁴
    A = h² = 1e-4 m²
    f_1 = 1.875104² / (2π) · sqrt(210e9 · 8.333e-10 / (7850 · 1e-4 · 0.1⁴))
        ≈ 826.6 Hz

The first FE mode usually appears as a *bending* mode (pair of degenerate
bending modes about y and z due to the square cross-section).

Pass criterion: predicted f_1 within 3% of analytical. We allow some
generosity because TET10 fundamental-frequency convergence has a known O(h²)
error from rotational inertia approximation.
"""

from __future__ import annotations

import pytest

pytest.importorskip("OCP", reason="cadquery-ocp not installed")
pytest.importorskip("gmsh", reason="gmsh not installed")

import numpy as np

from femas.cad.brep import BRep
from femas.materials.isotropic import IsotropicMaterial
from femas.mesh.mesher import mesh_brep
from femas.physics.boundary import DisplacementConstraint


def _make_cantilever_brep(length_mm: float = 100.0, h_mm: float = 10.0) -> BRep:
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.gp import gp_Pnt
    shape = BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0), length_mm, h_mm, h_mm).Shape()
    return BRep(shape, unit_to_m=1e-3)


def _classify_faces(brep: BRep, length_mm: float) -> dict[str, int]:
    faces = brep.faces()
    out: dict[str, int] = {}
    for f in faces:
        nx, _, _ = f.avg_normal
        cx_mm = f.centroid[0] * 1000.0
        if nx < -0.9 and cx_mm < 1e-3:
            out["x_min"] = f.index
        elif nx > 0.9 and abs(cx_mm - length_mm) < 1e-3:
            out["x_max"] = f.index
    return out


def _ccx_available() -> bool:
    try:
        from femas.solvers.calculix.runner import find_calculix
        find_calculix()
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _ccx_available(), reason="CalculiX (ccx) not on PATH")
def test_cantilever_first_natural_frequency(tmp_path):
    from femas.analysis.modal import run_modal

    L_mm = 100.0
    h_mm = 10.0
    L = L_mm * 1e-3
    h = h_mm * 1e-3
    E = 210e9
    rho = 7850.0
    nu = 0.3

    brep = _make_cantilever_brep(L_mm, h_mm)
    classes = _classify_faces(brep, L_mm)
    assert "x_min" in classes

    mesh = mesh_brep(brep, target_size_m=2.5e-3, order=2)
    steel = IsotropicMaterial(id="s", name="S", E=E, nu=nu, rho=rho)
    bcs = [
        DisplacementConstraint.fixed_support(
            name="root", part_id="p", face_ids=[classes["x_min"]],
        ),
    ]

    modal = run_modal(
        mesh=mesh, material=steel, boundary_conditions=bcs,
        n_modes=6, work_dir=tmp_path, keep_files=True, job_name="cant_modes",
    )

    # Closed-form first cantilever bending frequency
    I = h ** 4 / 12.0
    A = h ** 2
    beta_L = 1.875104
    f1_theory = (beta_L ** 2) / (2.0 * np.pi) * np.sqrt(E * I / (rho * A * L ** 4))

    f1_fe = float(modal.frequencies_hz[0])
    rel_err = abs(f1_fe - f1_theory) / f1_theory

    print(
        f"\n  Cantilever B8: theory f1 = {f1_theory:.2f} Hz, "
        f"FE f1 = {f1_fe:.2f} Hz, error = {rel_err*100:.2f}%"
    )
    print(f"  All FE frequencies (Hz): {[f'{f:.1f}' for f in modal.frequencies_hz]}")

    assert rel_err < 0.03, (
        f"f1 error {rel_err*100:.2f}% exceeds 3% gate. "
        f"FE={f1_fe:.2f} Hz, theory={f1_theory:.2f} Hz"
    )
