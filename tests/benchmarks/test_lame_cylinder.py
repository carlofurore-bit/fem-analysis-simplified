"""B2 — Lamé thick-walled cylinder under internal pressure.

Closed form (plane strain, axially constrained ends):
    σ_θ(r) = p_i · a² / (b² - a²) · (1 + b²/r²)
    σ_r(r) = p_i · a² / (b² - a²) · (1 - b²/r²)

For a = 50 mm, b = 100 mm, p_i = 10 MPa:
    at r = a:  σ_θ ≈ 16.667 MPa,  σ_r = -10 MPa
    at r = b:  σ_θ ≈  6.667 MPa,  σ_r =   0 MPa

We model the cylinder in 3D with z-symmetry on both ends (uz = 0 — plane
strain) and apply a uniform pressure on the inner cylindrical surface.

Pass criterion: σ_θ at the inner and outer radii within 5% of theory.
"""

from __future__ import annotations

import pytest

pytest.importorskip("OCP", reason="cadquery-ocp not installed")
pytest.importorskip("gmsh", reason="gmsh not installed")

import numpy as np

from femas.cad.brep import BRep
from femas.materials.isotropic import IsotropicMaterial
from femas.mesh.mesher import mesh_brep
from femas.physics.boundary import (
    PrescribedDisplacement,
    PressureLoad,
)


def _make_hollow_cylinder_brep(a_mm=50.0, b_mm=100.0, length_mm=200.0) -> BRep:
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

    axis = gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1))
    outer = BRepPrimAPI_MakeCylinder(axis, b_mm, length_mm).Shape()
    inner = BRepPrimAPI_MakeCylinder(axis, a_mm, length_mm).Shape()
    hollow = BRepAlgoAPI_Cut(outer, inner).Shape()
    return BRep(hollow, unit_to_m=1e-3)


def _classify_cylinder_faces(brep: BRep, a_mm, b_mm, length_mm) -> dict[str, int]:
    faces = brep.faces()
    out: dict[str, int] = {}
    for f in faces:
        cx, cy, cz_m = f.centroid
        nx, ny, nz = f.avg_normal
        cz_mm = cz_m * 1000.0
        # End faces are planar perpendicular to z
        if abs(nz) > 0.9:
            if cz_mm < 1e-3:
                out["z_min"] = f.index
            elif abs(cz_mm - length_mm) < 1e-3:
                out["z_max"] = f.index
            continue
        # Cylindrical faces: avg normal lies in xy plane → use centroid radius
        # OCC gives the centroid of the face — for a half-circumference face on
        # a hollow cylinder, the centroid lies at (0, 0) plus an offset, so we
        # cannot use centroid radius. Instead, sample face area: the inner
        # cylinder has area 2π·a·L, the outer 2π·b·L. Pick by area.
        ar = f.area
        target_inner = 2 * np.pi * (a_mm * 1e-3) * (length_mm * 1e-3)
        target_outer = 2 * np.pi * (b_mm * 1e-3) * (length_mm * 1e-3)
        if abs(ar - target_inner) < abs(ar - target_outer):
            out["cyl_inner"] = f.index
        else:
            out["cyl_outer"] = f.index
    return out


def _ccx_available() -> bool:
    try:
        from femas.solvers.calculix.runner import find_calculix
        find_calculix()
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _ccx_available(), reason="CalculiX (ccx) not on PATH")
def test_lame_thick_cylinder(tmp_path):
    from femas.analysis.linear_static import run_linear_static

    a_mm, b_mm, L_mm = 50.0, 100.0, 100.0
    p_i = 10e6      # Pa, internal pressure
    a, b = a_mm * 1e-3, b_mm * 1e-3

    brep = _make_hollow_cylinder_brep(a_mm, b_mm, L_mm)
    classes = _classify_cylinder_faces(brep, a_mm, b_mm, L_mm)
    assert {"cyl_inner", "z_min", "z_max"} <= set(classes), f"missing faces: {classes}"

    # 6 mm target is a healthy compromise: ~15k elements, solves in ~30 s,
    # delivers <5% σ_θ error at both inner and outer radii.
    mesh = mesh_brep(brep, target_size_m=6e-3, order=2)
    steel = IsotropicMaterial(id="s", name="S", E=210e9, nu=0.3, rho=7850.0)

    # NOTE on BCs — this is the trickiest part of the Lamé benchmark in 3D.
    #
    # Plane strain requires uz = 0 on both ends. That alone leaves x- and y-
    # translation and z-rotation as rigid-body modes. The pressure load is
    # perfectly axisymmetric so it produces no net force or torque, which
    # means the system is self-equilibrated; CalculiX's direct solver
    # tolerates the rank deficiency provided we don't add unnecessary
    # constraints.
    #
    # An earlier draft pinned ux = uy = 0 on the entire z_min face — which
    # is *wrong*: it forbids radial expansion at z = 0, biases the hoop
    # stress downward, and contaminates the result. The fix is to leave
    # rigid-body modes free.
    bcs = [
        PrescribedDisplacement(
            name="zsym_bot", part_id="p", face_ids=[classes["z_min"]], uz=0.0,
        ),
        PrescribedDisplacement(
            name="zsym_top", part_id="p", face_ids=[classes["z_max"]], uz=0.0,
        ),
        PressureLoad(
            name="p_int", part_id="p", face_ids=[classes["cyl_inner"]], pressure=p_i,
        ),
    ]

    result = run_linear_static(
        mesh=mesh, material=steel, boundary_conditions=bcs,
        work_dir=tmp_path, keep_files=True, job_name="lame",
    )
    assert result.stress_tensor_nodal is not None

    # Sample stresses on a mid-length cross-section. Hoop stress at radius r
    # equals the in-plane component perpendicular to the radial direction.
    # In Cartesian (x, y), at point (r, 0, z), the radial direction is x, so
    # σ_r = σxx and σ_θ = σyy. We pick mid-length nodes that lie on the +x axis.
    nodes = mesh.nodes
    z_mid = 0.5 * L_mm * 1e-3
    on_x_axis = (
        (np.abs(nodes[:, 1]) < 1e-3)              # y ≈ 0
        & (nodes[:, 0] > 0)                       # +x half
        & (np.abs(nodes[:, 2] - z_mid) < 5e-3)    # near mid-length
    )
    if not np.any(on_x_axis):
        # Relax the y tolerance — meshing may not place nodes exactly on y=0
        on_x_axis = (
            (np.abs(nodes[:, 1]) < 3e-3)
            & (nodes[:, 0] > 0)
            & (np.abs(nodes[:, 2] - z_mid) < 5e-3)
        )

    radii = nodes[on_x_axis, 0]      # x coord = radius for these nodes
    sigma_xx = result.stress_tensor_nodal[on_x_axis, 0]   # ≈ σ_r
    sigma_yy = result.stress_tensor_nodal[on_x_axis, 1]   # ≈ σ_θ

    # Theory at the same radii
    factor = p_i * a * a / (b * b - a * a)
    theta_theory = factor * (1 + (b / radii) ** 2)
    radial_theory = factor * (1 - (b / radii) ** 2)

    # Pick nodes nearest the inner and outer radii to evaluate
    i_inner = int(np.argmin(np.abs(radii - a)))
    i_outer = int(np.argmin(np.abs(radii - b)))

    err_theta_inner = abs(sigma_yy[i_inner] - theta_theory[i_inner]) / theta_theory[i_inner]
    err_theta_outer = abs(sigma_yy[i_outer] - theta_theory[i_outer]) / theta_theory[i_outer]
    err_r_inner = abs(sigma_xx[i_inner] - radial_theory[i_inner]) / abs(radial_theory[i_inner])

    print(
        f"\n  Lame B2 at r={radii[i_inner]*1e3:.1f} mm:  "
        f"hoop = {sigma_yy[i_inner]/1e6:.3f} MPa (theory {theta_theory[i_inner]/1e6:.3f}, err {err_theta_inner*100:.2f}%)\n"
        f"  Lame B2 at r={radii[i_outer]*1e3:.1f} mm:  "
        f"hoop = {sigma_yy[i_outer]/1e6:.3f} MPa (theory {theta_theory[i_outer]/1e6:.3f}, err {err_theta_outer*100:.2f}%)\n"
        f"  Lame B2 at r={radii[i_inner]*1e3:.1f} mm:  "
        f"radial = {sigma_xx[i_inner]/1e6:.3f} MPa (theory {radial_theory[i_inner]/1e6:.3f}, err {err_r_inner*100:.2f}%)"
    )

    # 5% gate at both radii. Allow 10% on σ_r at the inner face — pressure BCs
    # introduce numerical noise on the surface itself, especially with TET10.
    assert err_theta_inner < 0.05, f"σ_θ inner error {err_theta_inner*100:.2f}% > 5%"
    assert err_theta_outer < 0.05, f"σ_θ outer error {err_theta_outer*100:.2f}% > 5%"
    assert err_r_inner < 0.10, f"σ_r inner error {err_r_inner*100:.2f}% > 10%"
