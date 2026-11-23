"""B3 — Rectangular plate with central hole under uniaxial tension.

Geometry: 100 × 50 × 5 mm plate, central circular hole d = 10 mm (so d/W = 0.2).
Loading: σ_∞ = 100 MPa applied as Fx tension on the +x face.

Closed-form: K_t = σ_max / σ_∞ ≈ 2.96 for d/W = 0.2 (Peterson chart 4.1, far-
field nominal). So σ_max at the hole edge ≈ 296 MPa.

We use FixedSupport on the -x face. Saint-Venant decay (~one plate width) means
the boundary disturbance has died out by the hole at x = 50 mm.

Pass criterion: max von Mises on the hole surface within 10% of 296 MPa.
The 5% gate from the v1 plan is achievable with a finer mesh; on the coarser
mesh we use here for CI speed, 10% is realistic.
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


def _make_plate_with_hole_brep(
    W_mm=100.0, H_mm=50.0, t_mm=5.0, d_mm=10.0
) -> BRep:
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

    plate = BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0), W_mm, H_mm, t_mm).Shape()
    axis = gp_Ax2(gp_Pnt(W_mm / 2, H_mm / 2, 0), gp_Dir(0, 0, 1))
    hole = BRepPrimAPI_MakeCylinder(axis, d_mm / 2, t_mm).Shape()
    cut = BRepAlgoAPI_Cut(plate, hole).Shape()
    return BRep(cut, unit_to_m=1e-3)


def _classify_plate_faces(brep: BRep, W_mm, H_mm, t_mm, d_mm) -> dict[str, int]:
    faces = brep.faces()
    out: dict[str, int] = {}
    target_hole_area = np.pi * d_mm * t_mm     # mm^2
    for f in faces:
        cx, cy, cz = (c * 1000.0 for c in f.centroid)
        nx, ny, nz = f.avg_normal
        area_mm2 = f.area * 1e6
        if nx < -0.9 and cx < 1e-3:
            out["x_min"] = f.index
        elif nx > 0.9 and abs(cx - W_mm) < 1e-3:
            out["x_max"] = f.index
        elif (
            abs(area_mm2 - target_hole_area) / target_hole_area < 0.05
            and abs(cx - W_mm / 2) < 1e-3
            and abs(cy - H_mm / 2) < 1e-3
        ):
            # Cylindrical hole face: matches π·d·t area and sits at plate centre.
            out["hole"] = f.index
    return out


def _ccx_available() -> bool:
    try:
        from femas.solvers.calculix.runner import find_calculix
        find_calculix()
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _ccx_available(), reason="CalculiX (ccx) not on PATH")
def test_plate_with_hole_kt(tmp_path):
    from femas.analysis.linear_static import run_linear_static

    W_mm, H_mm, t_mm, d_mm = 100.0, 50.0, 5.0, 10.0
    sigma_inf = 100e6                                          # Pa
    # Tension force = σ_∞ × cross-section area = 100 MPa × 50 mm × 5 mm = 25 000 N
    F_total = sigma_inf * (H_mm * 1e-3) * (t_mm * 1e-3)

    brep = _make_plate_with_hole_brep(W_mm, H_mm, t_mm, d_mm)
    classes = _classify_plate_faces(brep, W_mm, H_mm, t_mm, d_mm)
    assert {"x_min", "x_max", "hole"} <= set(classes), f"missing faces: {classes}"

    # Pin min/max to target so we get a uniform mesh — the v1.6 mesher's
    # default auto-relaxation (max = 3 × target) lets flat regions grow to
    # 4.5 mm, which under-samples the stress field at the hole edge.
    mesh = mesh_brep(
        brep, target_size_m=1.5e-3, order=2,
        min_size_m=1.5e-3, max_size_m=1.5e-3,
    )
    steel = IsotropicMaterial(id="s", name="S", E=210e9, nu=0.3, rho=7850.0)

    bcs = [
        FixedSupport(name="fix", part_id="p", face_ids=[classes["x_min"]]),
        ForceLoad(
            name="tension", part_id="p",
            face_ids=[classes["x_max"]], fx=F_total,
        ),
    ]

    result = run_linear_static(
        mesh=mesh, material=steel, boundary_conditions=bcs,
        work_dir=tmp_path, keep_files=True, job_name="plate_hole",
    )

    # Maximum von Mises on the hole surface
    hole_corners = np.unique(mesh.surface_groups[classes["hole"]][:, :3].ravel())
    vm_hole = result.von_mises_nodal[hole_corners]
    sigma_max = float(vm_hole.max())

    sigma_max_theory = 296e6     # K_t · σ_∞ ≈ 2.96 · 100 MPa
    rel_err = abs(sigma_max - sigma_max_theory) / sigma_max_theory
    print(
        f"\n  Plate B3: theory sigma_max = {sigma_max_theory/1e6:.1f} MPa, "
        f"FE sigma_max = {sigma_max/1e6:.1f} MPa, error = {rel_err*100:.2f}%"
    )
    assert rel_err < 0.10, (
        f"σ_max error {rel_err*100:.2f}% exceeds 10% gate. "
        f"theory={sigma_max_theory/1e6:.1f} MPa, FE={sigma_max/1e6:.1f} MPa"
    )
