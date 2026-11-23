"""B7 — Spinning thin annular disk under centrifugal load.

Geometry: annular disk, inner radius a = 50 mm, outer b = 100 mm, thickness
t = 5 mm. Material: steel (E=210 GPa, ν=0.3, ρ=7850). Spin about z-axis at
ω = 1000 rad/s.

Closed form (Timoshenko, Theory of Elasticity, §32 — rotating disk with hole,
free at both edges, plane stress):
    σ_θ(r) = (3+ν)/8 · ρω² · (a² + b² + a²b²/r² − (1+3ν)/(3+ν) · r²)
At r = a (inner edge):
    σ_θ(a) = (3+ν)/4 · ρω² · (a²(1−ν)/(3+ν) + b²)
For our numbers: σ_θ(a) ≈ 68.2 MPa.

Rigid-body strategy: the centrifugal load is purely radial and self-
equilibrated, but a 3D solid still has 6 rigid-body modes. We pin three of
them with single-point ux/uy locks (at y- and x-axis intersections of the
outer edge — these only fix the *tangential* displacement at those points,
leaving radial expansion free) and lock uz on the bottom face.

Pass criterion: σ_θ at inner edge within 5% of theory.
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
from femas.physics.dynamics import RotationLoad


def _make_annular_disk_brep(a_mm: float, b_mm: float, t_mm: float) -> BRep:
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

    axis = gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1))
    outer = BRepPrimAPI_MakeCylinder(axis, b_mm, t_mm).Shape()
    inner = BRepPrimAPI_MakeCylinder(axis, a_mm, t_mm).Shape()
    return BRep(BRepAlgoAPI_Cut(outer, inner).Shape(), unit_to_m=1e-3)


def _classify_disk_faces(brep: BRep, t_mm: float) -> dict[str, int]:
    faces = brep.faces()
    out: dict[str, int] = {}
    for f in faces:
        cz_mm = f.centroid[2] * 1000.0
        nx, ny, nz = f.avg_normal
        if abs(nz) > 0.9:
            if cz_mm < 1e-3:
                out["z_min"] = f.index
            elif abs(cz_mm - t_mm) < 1e-3:
                out["z_max"] = f.index
    return out


def _ccx_available() -> bool:
    try:
        from femas.solvers.calculix.runner import find_calculix
        find_calculix()
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _ccx_available(), reason="CalculiX (ccx) not on PATH")
def test_spinning_disk_hoop_stress(tmp_path):
    from femas.analysis.linear_static import run_linear_static

    a_mm, b_mm, t_mm = 50.0, 100.0, 5.0
    omega = 1000.0
    a, b = a_mm * 1e-3, b_mm * 1e-3
    nu = 0.3
    rho = 7850.0
    E = 210e9

    brep = _make_annular_disk_brep(a_mm, b_mm, t_mm)
    classes = _classify_disk_faces(brep, t_mm)
    assert "z_min" in classes, f"missing z_min face: {classes}"

    mesh = mesh_brep(brep, target_size_m=2.5e-3, order=2)

    # Find single rigid-body anchor nodes:
    #   - on the +x axis (y≈0, x≈b): fix uy (tangential at this point)
    #   - on the +y axis (x≈0, y≈b): fix ux (tangential at this point)
    nodes = mesh.nodes
    z_mid = 0.5 * t_mm * 1e-3
    on_x_axis = (
        (np.abs(nodes[:, 1]) < 5e-3)
        & (nodes[:, 0] > b - 5e-3)
        & (np.abs(nodes[:, 2] - z_mid) < 3e-3)
    )
    on_y_axis = (
        (np.abs(nodes[:, 0]) < 5e-3)
        & (nodes[:, 1] > b - 5e-3)
        & (np.abs(nodes[:, 2] - z_mid) < 3e-3)
    )
    assert np.any(on_x_axis) and np.any(on_y_axis)
    anchor_x_node = int(np.argmax(on_x_axis))
    anchor_y_node = int(np.argmax(on_y_axis))

    steel = IsotropicMaterial(id="s", name="S", E=E, nu=nu, rho=rho)

    bcs = [
        # Pin out-of-plane motion on the bottom face
        DisplacementConstraint(
            name="z_lock", part_id="p", face_ids=[classes["z_min"]], fix_uz=True,
        ),
        # Single-point pins to remove the remaining x/y rigid-body modes
        DisplacementConstraint(
            name="anchor_x", part_id="p", face_ids=[classes["z_min"]],
            fix_uy=True,
            target_mode="point", target_node_ids=[anchor_x_node],
        ),
        DisplacementConstraint(
            name="anchor_y", part_id="p", face_ids=[classes["z_min"]],
            fix_ux=True,
            target_mode="point", target_node_ids=[anchor_y_node],
        ),
        RotationLoad(
            name="spin", part_id="p",
            axis_origin_m=(0.0, 0.0, 0.0),
            axis_direction=(0.0, 0.0, 1.0),
            omega_rad_s=omega,
        ),
    ]

    result = run_linear_static(
        mesh=mesh, material=steel, boundary_conditions=bcs,
        work_dir=tmp_path, keep_files=True, job_name="spin_disk",
    )

    # Closed-form hoop at r=a:
    sigma_theta_a_theory = (3 + nu) / 4 * rho * omega ** 2 * (
        a * a * (1 - nu) / (3 + nu) + b * b
    )

    # Sample σ_θ at the inner edge mid-thickness, on the +x axis (where σ_yy ≈ σ_θ).
    # Allow some tolerance on the radial position.
    inner_x_axis = (
        (nodes[:, 0] > a - 3e-3)
        & (nodes[:, 0] < a + 3e-3)
        & (np.abs(nodes[:, 1]) < 5e-3)
        & (np.abs(nodes[:, 2] - z_mid) < 3e-3)
    )
    if not np.any(inner_x_axis):
        # Relax further
        inner_x_axis = (
            (nodes[:, 0] > a - 6e-3)
            & (nodes[:, 0] < a + 6e-3)
            & (np.abs(nodes[:, 1]) < 8e-3)
            & (np.abs(nodes[:, 2] - z_mid) < 5e-3)
        )
    assert np.any(inner_x_axis), "no candidate node near (a, 0, t/2)"
    candidate_idx = np.argmin(
        np.abs(nodes[inner_x_axis, 0] - a)
        + np.abs(nodes[inner_x_axis, 1])
    )
    target_nodes = np.where(inner_x_axis)[0]
    sample_node = int(target_nodes[candidate_idx])
    sigma_yy_sample = result.stress_tensor_nodal[sample_node, 1]

    rel_err = abs(sigma_yy_sample - sigma_theta_a_theory) / sigma_theta_a_theory
    print(
        f"\n  Spinning disk B7 at r=a:  hoop_FE = {sigma_yy_sample/1e6:.3f} MPa, "
        f"theory = {sigma_theta_a_theory/1e6:.3f} MPa, error = {rel_err*100:.2f}%"
    )
    assert rel_err < 0.05, (
        f"σ_θ(a) error {rel_err*100:.2f}% exceeds 5% gate. "
        f"FE={sigma_yy_sample/1e6:.3f} MPa, theory={sigma_theta_a_theory/1e6:.3f} MPa"
    )
