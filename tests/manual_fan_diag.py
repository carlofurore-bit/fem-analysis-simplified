"""Programmatic diagnostic on the user's Fan_Simo.STEP file.

Goal: load the fan, mesh it, identify a sensible rotation axis, run linear
static with centrifugal load + auto-pin, and inspect the resulting
displacement field. Specifically:

1. Are the pinned nodes really at zero displacement?  (sanity check)
2. Is the displacement purely radial (perp to axis)?  (the user's concern)
3. Are there axial / non-symmetric components that would look "tilted"?

Run with:
    PYTHONPATH=src python tests/manual_fan_diag.py
"""

from __future__ import annotations

import os
import sys
import tempfile

import numpy as np

from femas.analysis.linear_static import run_linear_static
from femas.cad.brep import BRep
from femas.materials.isotropic import IsotropicMaterial
from femas.mesh.mesher import mesh_brep
from femas.physics.boundary import DisplacementConstraint, ForceLoad
from femas.physics.dynamics import RotationLoad, auto_pin_nodes_for_rotation


def main() -> int:
    step = r"C:\Users\Utente\Downloads\Fan_Simo.STEP"
    if not os.path.exists(step):
        print(f"ERROR: file not found: {step}")
        return 1

    print(f"Loading {step}...")
    # Native unit is mm (SolidWorks default)
    with open(step, "rb") as f:
        data = f.read()
    brep = BRep.from_step_bytes(data, unit_to_m=1e-3)
    bb_min, bb_max = brep.bounding_box()
    extent = np.asarray(bb_max) - np.asarray(bb_min)
    print(f"  bbox (m): min={bb_min}, max={bb_max}")
    print(f"  extent (mm): {(extent * 1e3).round(2).tolist()}")

    faces = brep.faces()
    print(f"  {len(faces)} B-rep faces")

    # Find candidate AXIS faces: any face that's a cylinder / cone / sphere /
    # revolution. Show full origin (including y/z offsets) so we can spot
    # which cylinders are on the central spin axis vs which are off-center
    # bolt holes.
    print("\nLooking for cylindrical / curved axis-candidate faces...")
    body_center = (np.asarray(bb_min) + np.asarray(bb_max)) / 2.0
    print(f"  body center (mm): {(body_center * 1e3).round(3).tolist()}")

    candidates = []
    for f in faces:
        try:
            origin, direction, radius, kind = brep.axis_from_face(f.index)
        except Exception:
            continue
        if kind == "manual":
            continue
        # Distance from body center to this face's axis line
        rel = body_center - np.asarray(origin)
        d_arr = np.asarray(direction); d_arr /= np.linalg.norm(d_arr)
        axial_offset = float(rel @ d_arr)
        perp = rel - axial_offset * d_arr
        center_to_axis = float(np.linalg.norm(perp))
        candidates.append((f.index, origin, direction, radius, kind,
                          f.area, center_to_axis))
        print(f"  face {f.index:3d}  {kind:9s}  R={radius*1e3:6.2f} mm  "
              f"A={f.area*1e6:7.1f} mm2  "
              f"origin=({origin[0]*1e3:6.2f},{origin[1]*1e3:6.2f},{origin[2]*1e3:6.2f})  "
              f"dir=({direction[0]:5.2f},{direction[1]:5.2f},{direction[2]:5.2f})  "
              f"axis-to-body-center={center_to_axis*1e3:5.2f} mm")

    if not candidates:
        print("No curved-axis faces found.")
        return 1

    # Pick the cylinder whose axis line passes CLOSEST to the body's
    # geometric center. That's the true spin axis (vs bolt holes which sit
    # offset from center).
    cyl_candidates = [c for c in candidates if c[4] == "cylinder"]
    if not cyl_candidates:
        cyl_candidates = candidates
    cyl_candidates.sort(key=lambda c: c[6])      # by axis-to-body-center asc
    fid, origin, direction, radius, kind, area, ctoa = cyl_candidates[0]
    print(f"\nPicked face {fid} ({kind}) as rotation axis "
          f"(closest axis to body center: {ctoa*1e3:.2f} mm):")
    print(f"  origin (mm) = {(np.asarray(origin) * 1e3).round(3).tolist()}")
    print(f"  direction   = {[round(c, 4) for c in direction]}")
    print(f"  radius (mm) = {radius * 1e3:.3f}")

    # Mesh
    print("\nMeshing at target 3 mm, TET10...")
    mesh = mesh_brep(brep, target_size_m=3e-3, order=2)
    print(f"  {mesh.num_nodes} nodes, {mesh.num_elements} TET10 elements")

    # Auto-pin
    pin_ids, r_pin = auto_pin_nodes_for_rotation(
        mesh.nodes, origin, direction
    )
    print(f"\nAuto-pin: {len(pin_ids)} nodes within r={r_pin*1e3:.2f} mm of axis")
    if pin_ids:
        pinned_coords = mesh.nodes[pin_ids]
        d_arr = np.asarray(direction); d_arr /= np.linalg.norm(d_arr)
        o_arr = np.asarray(origin)
        rel = pinned_coords - o_arr
        axial = rel @ d_arr
        perp = rel - axial[:, None] * d_arr[None, :]
        r_actual = np.linalg.norm(perp, axis=1)
        print(f"  pinned radial r in [{r_actual.min()*1e3:.3f}, {r_actual.max()*1e3:.3f}] mm")
        print(f"  pinned axial t in [{axial.min()*1e3:.3f}, {axial.max()*1e3:.3f}] mm  "
              f"(spans {(axial.max() - axial.min())*1e3:.2f} mm)")
        body_extent = float(np.linalg.norm(np.array(bb_max) - np.array(bb_min)))
        print(f"  body diagonal = {body_extent*1e3:.2f} mm")
        print(f"  pinned axial extent / body diag = "
              f"{(axial.max() - axial.min()) / body_extent * 100:.1f}%")

    # Setup BCs and run
    print("\nSetting up linear-static with centrifugal load at 3000 RPM...")
    omega = RotationLoad.rpm_to_rad_s(3000.0)
    rot = RotationLoad(
        name="spin", part_id="fan",
        axis_origin_m=origin, axis_direction=direction,
        omega_rad_s=omega,
    )
    pin = DisplacementConstraint(
        name="auto-pin", part_id="fan",
        fix_ux=True, fix_uy=True, fix_uz=True,
        target_mode="point",
        target_node_ids=list(pin_ids),
    )
    # Pick material from CLI arg: "steel" (default) or "pla"
    material_choice = sys.argv[1] if len(sys.argv) > 1 else "steel"
    if material_choice == "pla":
        mat = IsotropicMaterial(
            id="pla", name="PLA", E=3.5e9, nu=0.36, rho=1240.0,
            sigma_y=60e6, sigma_u=65e6,
        )
    else:
        mat = IsotropicMaterial(
            id="s", name="Steel", E=210e9, nu=0.3, rho=7850.0,
            sigma_y=250e6, sigma_u=420e6,
        )
    print(f"\nMaterial: {mat.name}  E={mat.E:.3e} Pa  nu={mat.nu}  rho={mat.rho} kg/m3")
    steel = mat

    work = tempfile.mkdtemp(prefix="femas_fan_diag_")
    print(f"  CalculiX work dir: {work}")
    try:
        result = run_linear_static(
            mesh=mesh, material=steel, boundary_conditions=[pin, rot],
            work_dir=work, keep_files=True, job_name="fan_spin",
        )
    except Exception as exc:
        print(f"SOLVE FAILED: {exc!r}")
        import traceback; traceback.print_exc()
        return 1

    u = result.displacement
    print(f"\n=== RESULTS ===")
    print(f"  |U| stats: min={float(np.linalg.norm(u, axis=1).min()):.3e}, "
          f"max={float(np.linalg.norm(u, axis=1).max()):.3e}, "
          f"mean={float(np.linalg.norm(u, axis=1).mean()):.3e} m")

    # Check 1: pinned nodes really at zero?
    u_pin = u[pin_ids]
    pin_mag = np.linalg.norm(u_pin, axis=1)
    print(f"\n  pinned-node |U|: max={pin_mag.max():.3e} m  "
          f"(should be ~0 — actually {pin_mag.max()*1e9:.1f} nm)")

    # Check 2: decompose U into axial / radial / tangential per node
    d_arr = np.asarray(direction); d_arr /= np.linalg.norm(d_arr)
    o_arr = np.asarray(origin)
    rel = mesh.nodes - o_arr
    axial_coord = rel @ d_arr
    perp_pos = rel - axial_coord[:, None] * d_arr[None, :]
    r_pos = np.linalg.norm(perp_pos, axis=1)
    radial_hat = np.zeros_like(perp_pos)
    nz = r_pos > 1e-9
    radial_hat[nz] = perp_pos[nz] / r_pos[nz, None]
    # Tangential direction = axis × radial (so it spins with rotation)
    tang_hat = np.cross(d_arr, radial_hat)

    u_axial = (u * d_arr[None, :]).sum(axis=1)
    u_radial = (u * radial_hat).sum(axis=1)
    u_tangential = (u * tang_hat).sum(axis=1)

    print(f"\n  U decomposed in cylindrical frame (about the rotation axis):")
    print(f"    axial   U: min={u_axial.min():.3e},  max={u_axial.max():.3e},  "
          f"|mean|={np.abs(u_axial).mean():.3e}  m")
    print(f"    radial  U: min={u_radial.min():.3e},  max={u_radial.max():.3e},  "
          f"|mean|={np.abs(u_radial).mean():.3e}  m  &lt;- should DOMINATE for centrifugal")
    print(f"    tang    U: min={u_tangential.min():.3e},  max={u_tangential.max():.3e},  "
          f"|mean|={np.abs(u_tangential).mean():.3e}  m  &lt;- should be tiny (no torque)")

    # Compute the "purity" of radial deformation
    u_mag = np.linalg.norm(u, axis=1)
    mask = u_mag > u_mag.max() * 0.01           # consider only meaningfully-displaced nodes
    if mask.any():
        radial_frac = float((u_radial[mask] ** 2).sum() / (u_mag[mask] ** 2).sum())
        axial_frac = float((u_axial[mask] ** 2).sum() / (u_mag[mask] ** 2).sum())
        tang_frac = float((u_tangential[mask] ** 2).sum() / (u_mag[mask] ** 2).sum())
        print(f"\n  Energy fractions on significantly-displaced nodes:")
        print(f"    radial:     {radial_frac*100:.1f}%   &lt;- want ~95-100%")
        print(f"    axial:      {axial_frac*100:.1f}%")
        print(f"    tangential: {tang_frac*100:.1f}%")
        if radial_frac < 0.85:
            print("\n  ⚠ Less than 85% radial — there IS axial / tangential drift.")

    # Where is the max displacement? Print the radial position of the max-|U| node
    imax = int(np.argmax(u_mag))
    print(f"\n  Node with max |U| (#{imax}): r={r_pos[imax]*1e3:.2f} mm  "
          f"|U|={u_mag[imax]:.3e} m  "
          f"U=({u[imax, 0]:.3e}, {u[imax, 1]:.3e}, {u[imax, 2]:.3e})")
    print(f"    its radial component = {u_radial[imax]:.3e} m")
    print(f"    its axial   component = {u_axial[imax]:.3e} m")
    print(f"    its tangential        = {u_tangential[imax]:.3e} m")

    return 0


if __name__ == "__main__":
    sys.exit(main())
