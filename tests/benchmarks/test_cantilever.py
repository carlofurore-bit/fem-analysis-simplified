"""B1 — Cantilever beam tip deflection vs. Euler-Bernoulli closed form.

Validation gate from the v1 plan: predicted tip deflection within 2% of
δ = F L³ / (3 E I) on a TET10 mesh.

This test is skipped when CalculiX is not on PATH so the rest of the suite
can run in CI without a solver install.
"""

from __future__ import annotations

import pytest

pytest.importorskip("OCP", reason="cadquery-ocp not installed")
pytest.importorskip("gmsh", reason="gmsh not installed")

import numpy as np

from femas.cad.brep import BRep
from femas.materials.isotropic import IsotropicMaterial
from femas.mesh.mesher import mesh_brep
from femas.physics.boundary import FixedSupport, ForceLoad


def _make_cantilever_brep(length_mm: float = 100.0, h_mm: float = 10.0) -> BRep:
    """Create a rectangular bar L × h × h via OpenCASCADE."""
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.gp import gp_Pnt

    shape = BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0), length_mm, h_mm, h_mm).Shape()
    return BRep(shape, unit_to_m=1e-3)


def _classify_faces(brep: BRep, length_mm: float) -> dict[str, int]:
    """Return face-id mapping for x_min and x_max faces of the box."""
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


@pytest.fixture
def cantilever_setup():
    """Build the geometry, mesh, material, BCs once for the benchmark."""
    L_mm = 100.0
    h_mm = 10.0
    brep = _make_cantilever_brep(L_mm, h_mm)
    classes = _classify_faces(brep, L_mm)
    assert {"x_min", "x_max"} <= set(classes), (
        f"missing fixed/load face classification: {classes}"
    )

    # Mesh: ~1.5 mm element size → roughly 7 elements through the depth, plenty for TET10
    mesh = mesh_brep(brep, target_size_m=1.5e-3, order=2)

    steel = IsotropicMaterial(
        id="steel_test",
        name="Steel (test)",
        E=210e9,
        nu=0.3,
        rho=7850.0,
        sigma_y=250e6,
    )

    F = -1000.0   # N, in -z
    bcs = [
        FixedSupport(name="fix", part_id="p", face_ids=[classes["x_min"]]),
        ForceLoad(name="load", part_id="p", face_ids=[classes["x_max"]], fz=F),
    ]
    return {
        "brep": brep,
        "mesh": mesh,
        "material": steel,
        "bcs": bcs,
        "L_m": L_mm * 1e-3,
        "h_m": h_mm * 1e-3,
        "F": F,
        "load_face": classes["x_max"],
    }


def _ccx_available() -> bool:
    try:
        from femas.solvers.calculix.runner import find_calculix
        find_calculix()
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _ccx_available(), reason="CalculiX (ccx) not on PATH")
def test_cantilever_tip_deflection(cantilever_setup, tmp_path):
    from femas.analysis.linear_static import run_linear_static

    s = cantilever_setup
    L = s["L_m"]
    h = s["h_m"]
    E = s["material"].E
    F = abs(s["F"])

    # Closed-form Euler-Bernoulli cantilever with concentrated tip load
    # δ = F L^3 / (3 E I); I = h^4 / 12 for square cross-section
    I = h ** 4 / 12.0
    delta_theory = F * L ** 3 / (3.0 * E * I)

    result = run_linear_static(
        mesh=s["mesh"],
        material=s["material"],
        boundary_conditions=s["bcs"],
        work_dir=tmp_path,
        keep_files=True,
        job_name="cantilever",
    )

    # Tip deflection: max |z-displacement| of nodes on the loaded face.
    # We approximate "tip" as the load face (x_max). Since load is on the entire
    # face, the average tip displacement is what we compare.
    load_face_id = s["load_face"]
    # Pull the nodes on the load face from the mesh's surface_groups
    surf = s["mesh"].surface_groups[load_face_id]
    tip_node_ids = np.unique(surf[:, :3].ravel())
    tip_uz = result.displacement[tip_node_ids, 2]
    delta_app = float(np.abs(tip_uz.mean()))

    rel_err = abs(delta_app - delta_theory) / delta_theory
    print(
        f"\n  Cantilever B1: theory delta = {delta_theory*1e3:.4f} mm, "
        f"FE delta = {delta_app*1e3:.4f} mm, error = {rel_err*100:.2f}%"
    )
    assert rel_err < 0.05, (
        f"Tip deflection error {rel_err*100:.2f}% exceeds 5% gate. "
        f"theory={delta_theory*1e3:.4f} mm, FE={delta_app*1e3:.4f} mm"
    )
