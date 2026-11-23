"""CalculiX `.inp` writer for linear static analysis.

CalculiX consumes a subset of Abaqus syntax. The trickiest piece is element
node ordering: gmsh emits TET10 with nodes ordered

    [c0, c1, c2, c3, m01, m12, m20, m30, m32, m31]

while CalculiX C3D10 expects

    [c0, c1, c2, c3, m01, m12, m20, m30, m31, m32]

i.e. the last two midside nodes are swapped. We apply that permutation here.

References:
- gmsh node-ordering chapter ("Node ordering for higher-order elements")
- Abaqus C3D10 element diagram (any standard reference)
"""

from __future__ import annotations

from pathlib import Path
from typing import IO

import numpy as np

from femas.materials.isotropic import IsotropicMaterial
from femas.mesh.mesh_data import MeshData
from femas.physics.boundary import (
    BoundaryCondition,
    DisplacementConstraint,
    ForceLoad,
    PressureLoad,
)
from femas.physics.dynamics import GravityLoad, RotationLoad


# Re-order gmsh TET10 → CalculiX C3D10 (positions 8 and 9 swap)
GMSH_TO_C3D10 = np.array([0, 1, 2, 3, 4, 5, 6, 7, 9, 8], dtype=np.int32)
# Linear: identical ordering
GMSH_TO_C3D4 = np.array([0, 1, 2, 3], dtype=np.int32)


def _replace_target_mode(bc, new_mode: str):
    """Return a shallow copy of `bc` with `target_mode` overridden.

    Used to defensively normalise a `target_mode="point"` constraint that
    has no picked node into face-mode — otherwise the inp emitter would
    silently drop it (no nset, no boundary, no constraint).
    """
    import dataclasses
    return dataclasses.replace(bc, target_mode=new_mode)


def _permutation_for(order: int) -> np.ndarray:
    if order == 2:
        return GMSH_TO_C3D10
    if order == 1:
        return GMSH_TO_C3D4
    raise ValueError(f"Unsupported element order: {order}")


def _element_type(order: int) -> str:
    if order == 2:
        return "C3D10"
    if order == 1:
        return "C3D4"
    raise ValueError(f"Unsupported element order: {order}")


def _write_nodes(f: IO, nodes: np.ndarray) -> None:
    f.write("*NODE\n")
    # CalculiX expects node IDs starting at 1
    for i, (x, y, z) in enumerate(nodes, start=1):
        f.write(f"{i}, {x:.9e}, {y:.9e}, {z:.9e}\n")


def _write_elements(f: IO, elements: np.ndarray, order: int) -> None:
    perm = _permutation_for(order)
    elem_type = _element_type(order)
    f.write(f"*ELEMENT, TYPE={elem_type}, ELSET=BODY\n")
    elements_renum = elements[:, perm] + 1   # 1-based
    if order == 2:
        for i, row in enumerate(elements_renum, start=1):
            # CalculiX accepts continued lines; one element per line is fine but long.
            # We split at 10 nodes/line max (Abaqus limit per *ELEMENT line is 16).
            f.write(
                f"{i}, "
                f"{row[0]}, {row[1]}, {row[2]}, {row[3]}, "
                f"{row[4]}, {row[5]}, {row[6]}, {row[7]},\n"
                f"{row[8]}, {row[9]}\n"
            )
    else:
        for i, row in enumerate(elements_renum, start=1):
            f.write(f"{i}, {row[0]}, {row[1]}, {row[2]}, {row[3]}\n")


def _write_node_set(f: IO, name: str, node_ids_1based: np.ndarray) -> None:
    f.write(f"*NSET, NSET={name}\n")
    # 16 ids per line per Abaqus convention
    for i in range(0, len(node_ids_1based), 16):
        chunk = node_ids_1based[i : i + 16]
        f.write(", ".join(str(int(n)) for n in chunk) + ",\n" if i + 16 < len(node_ids_1based) else
                ", ".join(str(int(n)) for n in chunk) + "\n")


def _write_element_face_set(
    f: IO,
    name: str,
    elem_face_pairs: list[tuple[int, int]],
) -> None:
    """Write a *SURFACE definition (TYPE=ELEMENT) listing (element, face_id) pairs.

    For C3D10/C3D4 the face_id ∈ {1, 2, 3, 4} per Abaqus convention:
        face 1: nodes 1-2-3 (opposite node 4)
        face 2: nodes 1-2-4 (opposite node 3)
        face 3: nodes 2-3-4 (opposite node 1)
        face 4: nodes 1-3-4 (opposite node 2)
    """
    elset_name = f"{name}_E"
    f.write(f"*ELSET, ELSET={elset_name}\n")
    elem_ids = sorted({e for e, _ in elem_face_pairs})
    for i in range(0, len(elem_ids), 16):
        chunk = elem_ids[i : i + 16]
        f.write(", ".join(str(int(n)) for n in chunk) + "\n")
    # Group pairs by face id; CalculiX accepts multiple "S<n>" lines in *SURFACE.
    by_face: dict[int, list[int]] = {}
    for e, fid in elem_face_pairs:
        by_face.setdefault(fid, []).append(e)
    f.write(f"*SURFACE, NAME={name}, TYPE=ELEMENT\n")
    for fid, elist in by_face.items():
        for eid in elist:
            f.write(f"{eid}, S{fid}\n")


def _consistent_face_lumping(
    mesh: MeshData,
    face_ids: list[int],
    F_total: tuple[float, float, float],
) -> dict[int, tuple[float, float, float]]:
    """Split a total force into per-node nodal forces using the energy-equivalent
    consistent lumping for the surface elements that triangulate the face.

    For TRI3 (linear triangle) of area A under constant traction t = F/A_total,
    consistent nodal forces ∫ N_i dA · t put A/3 on each of the 3 corners.

    For TRI6 (quadratic triangle), the same integral gives:
        - corners:    0
        - midpoints:  A/3 each
    (Sum = A · t, matching the applied force on that element.)

    Reference: Bathe, *Finite Element Procedures*, §4.2.2 ("Consistent vs.
    lumped element nodal forces"). The TRI6 corner-zero result is non-
    intuitive but follows directly from integrating the quadratic shape
    functions over the triangle.

    Returns a dict mapping 0-based node id → (fx, fy, fz) accumulated from
    every surface triangle on the listed face(s).
    """
    out: dict[int, list[float]] = {}
    Fx, Fy, Fz = float(F_total[0]), float(F_total[1]), float(F_total[2])

    # Total face area: sum over every element on the listed face(s)
    total_area = 0.0
    elem_records: list[tuple[np.ndarray, float, int]] = []   # (node_ids, area, n_per_surf)
    for fid in face_ids:
        grp = mesh.surface_groups.get(fid)
        if grp is None:
            continue
        n_per_surf = grp.shape[1]
        for tri in grp:
            corners = tri[:3]
            p1 = mesh.nodes[corners[0]]
            p2 = mesh.nodes[corners[1]]
            p3 = mesh.nodes[corners[2]]
            cross = np.cross(p2 - p1, p3 - p1)
            area = 0.5 * float(np.linalg.norm(cross))
            if area <= 0:
                continue
            total_area += area
            elem_records.append((np.asarray(tri, dtype=np.int64), area, n_per_surf))

    if total_area <= 0:
        return {}

    # Constant traction t = F / A_total
    tx, ty, tz = Fx / total_area, Fy / total_area, Fz / total_area

    # Distribute per element. For each element we ADD its contribution to
    # the per-node accumulator.
    for node_ids, area, n_per_surf in elem_records:
        if n_per_surf >= 6:
            # TRI6: corners get 0, midpoints get A/3 · t
            mid_contribution = area / 3.0
            for k in (3, 4, 5):
                nid = int(node_ids[k])
                acc = out.setdefault(nid, [0.0, 0.0, 0.0])
                acc[0] += mid_contribution * tx
                acc[1] += mid_contribution * ty
                acc[2] += mid_contribution * tz
        else:
            # TRI3: each corner gets A/3 · t
            corner_contribution = area / 3.0
            for k in (0, 1, 2):
                nid = int(node_ids[k])
                acc = out.setdefault(nid, [0.0, 0.0, 0.0])
                acc[0] += corner_contribution * tx
                acc[1] += corner_contribution * ty
                acc[2] += corner_contribution * tz
    # Convert lists to tuples for the return type
    return {nid: (v[0], v[1], v[2]) for nid, v in out.items()}


def _gather_face_nodes(mesh: MeshData, face_ids: list[int]) -> np.ndarray:
    """Return all unique 0-indexed node ids belonging to the given OCC face groups."""
    if not face_ids:
        return np.zeros(0, dtype=np.int64)
    rows = []
    for fid in face_ids:
        grp = mesh.surface_groups.get(fid)
        if grp is None:
            continue
        rows.append(grp.ravel())
    if not rows:
        return np.zeros(0, dtype=np.int64)
    return np.unique(np.concatenate(rows))


def _build_elem_face_pairs(
    mesh: MeshData, face_ids: list[int]
) -> list[tuple[int, int]]:
    """Map surface triangles to (element_id_1based, abaqus_face_id) pairs.

    For each surface tri (the corner-node trio), find the volume element that
    contains those three nodes; the missing fourth corner determines the face id.

    Abaqus C3D10/C3D4 face-to-corners map (1-based corners 1..4):
        face 1: {1,2,3}    (opposite corner 4)
        face 2: {1,4,2}    (opposite corner 3)
        face 3: {2,4,3}    (opposite corner 1)
        face 4: {3,4,1}    (opposite corner 2)
    """
    if not face_ids:
        return []
    elements = mesh.elements
    # Volume corners are columns 0..3 (gmsh and CalculiX agree on corner positions).
    n_elem = elements.shape[0]
    # Build map from sorted-corner-triplet -> (element_id_0based, face_id_1based)
    face_lookup: dict[tuple[int, int, int], tuple[int, int]] = {}
    # Each tet has 4 faces; opposite corner determines face id
    # Mapping: opposite corner index (0-based) -> abaqus face id
    opposite_to_face_id = {3: 1, 2: 2, 0: 3, 1: 4}
    for e in range(n_elem):
        c0, c1, c2, c3 = elements[e, 0], elements[e, 1], elements[e, 2], elements[e, 3]
        all_combos = [
            (3, sorted([int(c0), int(c1), int(c2)])),
            (2, sorted([int(c0), int(c1), int(c3)])),
            (0, sorted([int(c1), int(c2), int(c3)])),
            (1, sorted([int(c0), int(c2), int(c3)])),
        ]
        for opp_idx, sorted_tri in all_combos:
            face_lookup[tuple(sorted_tri)] = (e, opposite_to_face_id[opp_idx])

    pairs: list[tuple[int, int]] = []
    for fid in face_ids:
        grp = mesh.surface_groups.get(fid)
        if grp is None:
            continue
        # Use only the corner nodes (first 3 columns), regardless of TRI3 vs TRI6
        corners = grp[:, :3]
        for tri in corners:
            key = tuple(sorted(int(n) for n in tri))
            entry = face_lookup.get(key)
            if entry is None:
                continue
            elem_idx, face_id = entry
            pairs.append((elem_idx + 1, face_id))   # 1-based element id
    return pairs


def write_inp(
    path: str | Path,
    *,
    mesh: MeshData,
    material: IsotropicMaterial,
    boundary_conditions: list[BoundaryCondition],
    analysis_name: str = "static",
    analysis_kind: str = "static",
    n_modes: int = 6,
    solver_method: str = "direct",
) -> Path:
    """Write a CalculiX `.inp` file.

    Parameters
    ----------
    analysis_kind : "static" | "modal"
        "static" writes a *STATIC step (default; loads applied).
        "modal" writes a *FREQUENCY step requesting `n_modes` eigenfrequencies
        and matched mode shapes; loads are ignored.
    solver_method : "direct" | "iterative_cholesky" | "iterative_scaling"
        "direct" (default) → CalculiX's SPOOLES sparse direct factorization.
        Best accuracy, RAM scales > N¹·⁵, can crash on large meshes.
        "iterative_cholesky" → preconditioned conjugate gradient with
        incomplete Cholesky preconditioner. Lower memory, slower per iter,
        ideal for large well-conditioned problems.
        "iterative_scaling" → preconditioned CG with scaling preconditioner.

    All inputs SI. Output `.inp` is plain ASCII.
    """
    path = Path(path)

    with open(path, "w", encoding="ascii") as f:
        f.write(f"** femas {analysis_name}\n")
        f.write(f"** material: {material.name}\n")
        f.write("*HEADING\n")
        f.write(f"FEM Analysis Simplified - {analysis_name}\n")

        _write_nodes(f, mesh.nodes)
        _write_elements(f, mesh.elements, mesh.element_order)

        # Per-BC node sets / surface sets. For face-mode constraints and force
        # loads we emit a node-set that names every node on the target face(s);
        # for point-mode BCs we use the explicit `target_node_ids` directly
        # in the load/boundary section, no nset needed.
        #
        # Constraints with a rotation lock get a *RIGID BODY MPC. The
        # reference node MUST be a fresh node that is NOT part of any
        # element, otherwise CalculiX silently fails to enforce the rigid
        # constraint (the element-stiffness contribution through that same
        # node interferes with the MPC and the body comes out under-
        # constrained). We synthesize one new node per rotation-locked
        # constraint, place it at the chosen reference position (the picked
        # point or the face centroid), and use it as REF NODE.
        bc_nset_names: dict[str, str] = {}
        bc_surf_names: dict[str, str] = {}
        bc_rigid_ref: dict[str, int] = {}     # bc_id → 1-based reference node id
        next_synth_id = mesh.num_nodes + 1

        for i, bc in enumerate(boundary_conditions):
            tag = f"BC{i:03d}"
            if isinstance(bc, DisplacementConstraint):
                # Normalise: a "point-mode" constraint with no picked node
                # falls through to face-mode (otherwise the writer skips it
                # entirely — which is the bug that left top + bottom
                # un-pinned with the incastro preset prior to v1.6.1).
                if bc.target_mode == "point" and not bc.target_node_ids:
                    bc = _replace_target_mode(bc, "face")
                face_node_ids = _gather_face_nodes(mesh, bc.face_ids)   # 0-based
                # Decide whether this constraint actually needs a *RIGID BODY MPC.
                # For FACE-mode constraints, pinning all 3 translation DOFs on
                # every face node already removes all 6 rigid-body modes — the
                # face is geometrically clamped. The MPC adds nothing and
                # (empirically) interacts badly with element-stiffness coupling
                # at solid-body nodes, producing under-constrained results. So
                # we only emit *RIGID BODY for POINT-mode rotation locks, where
                # the rotation DOFs add real meaning (single-point clamp via a
                # rigid-coupling region). For face-mode "Lock all 6", we silently
                # downgrade to translation-only locks, which is mathematically
                # the same clamp.
                use_mpc = (
                    bc.has_rotation_lock
                    and bc.target_mode == "point"
                    and bool(bc.target_node_ids)   # user actually picked a point
                    and len(face_node_ids) > 0
                )
                if use_mpc:
                    if bc.target_node_ids:
                        ref_pos = mesh.nodes[int(bc.target_node_ids[0])]
                    else:
                        ref_pos = mesh.nodes[face_node_ids].mean(axis=0)
                    synth_id = next_synth_id
                    next_synth_id += 1
                    f.write("*NODE\n")
                    f.write(
                        f"{synth_id}, {ref_pos[0]:.9e}, {ref_pos[1]:.9e}, {ref_pos[2]:.9e}\n"
                    )
                    slaves = face_node_ids + 1   # 1-based
                    nset = f"{tag}_RB"
                    _write_node_set(f, nset, slaves)
                    bc_nset_names[bc.id] = nset
                    bc_rigid_ref[bc.id] = synth_id
                    f.write(
                        f"*RIGID BODY, NSET={nset}, REF NODE={synth_id}\n"
                    )
                elif bc.target_mode == "point":
                    # Point-mode pure translation lock — single node, no nset
                    continue
                else:
                    # Face-mode pure translation lock — emit the face nset
                    if len(face_node_ids) == 0:
                        continue
                    nset = f"{tag}_N"
                    _write_node_set(f, nset, face_node_ids + 1)
                    bc_nset_names[bc.id] = nset
            elif isinstance(bc, ForceLoad):
                if bc.target_mode == "point":
                    continue
                node_ids = _gather_face_nodes(mesh, bc.face_ids) + 1
                if len(node_ids) == 0:
                    continue
                nset = f"{tag}_N"
                _write_node_set(f, nset, node_ids)
                bc_nset_names[bc.id] = nset
            elif isinstance(bc, PressureLoad):
                pairs = _build_elem_face_pairs(mesh, bc.face_ids)
                if not pairs:
                    continue
                sname = f"{tag}_S"
                _write_element_face_set(f, sname, pairs)
                bc_surf_names[bc.id] = sname

        # Material card
        f.write(f"*MATERIAL, NAME=MAT_{material.id}\n")
        f.write("*ELASTIC\n")
        f.write(f"{material.E:.6e}, {material.nu:.6f}\n")
        f.write(f"*DENSITY\n{material.rho:.6e}\n")
        f.write(f"*SOLID SECTION, ELSET=BODY, MATERIAL=MAT_{material.id}\n")

        # Step
        if analysis_kind == "modal":
            f.write("*STEP\n")
            f.write("*FREQUENCY\n")
            f.write(f"{int(n_modes)}\n")
        else:
            f.write("*STEP\n")
            if solver_method == "iterative_cholesky":
                f.write("*STATIC, SOLVER=ITERATIVE CHOLESKY\n")
            elif solver_method == "iterative_scaling":
                f.write("*STATIC, SOLVER=ITERATIVE SCALING\n")
            else:
                f.write("*STATIC\n")

        # Boundary conditions: per-DOF displacement constraints
        for bc in boundary_conditions:
            if not isinstance(bc, DisplacementConstraint):
                continue
            # Determine the list of TARGETS (1-based node-id strings or set
            # names) to write the *BOUNDARY for. Order of preference:
            #   1) rotation-locked → reference node of the *RIGID BODY MPC
            #      (single node, has DOFs 1-6 via the MPC)
            #   2) point-mode pure translation → ALL nodes in target_node_ids
            #      (each gets the same DOF lock — this is how the rotation
            #      auto-pin pins multiple shaft nodes with one BC)
            #   3) face-mode pure translation → face node set name
            targets: list[str] = []
            if bc.id in bc_rigid_ref:
                targets = [str(bc_rigid_ref[bc.id])]
            elif bc.target_mode == "point":
                if not bc.target_node_ids:
                    continue
                # Emit *BOUNDARY for EVERY listed target node, not just the
                # first. Previously this bug silently dropped all-but-the-
                # first node of multi-node point pins (e.g. the rotation
                # auto-pin), leaving the body under-constrained and the
                # solver producing garbage displacements.
                targets = [str(int(nid) + 1) for nid in bc.target_node_ids]
            else:
                tgt = bc_nset_names.get(bc.id)
                if tgt is None:
                    continue
                targets = [tgt]
            dof_writes: list[tuple[int, float]] = []
            if bc.fix_ux:
                dof_writes.append((1, bc.ux_value))
            if bc.fix_uy:
                dof_writes.append((2, bc.uy_value))
            if bc.fix_uz:
                dof_writes.append((3, bc.uz_value))
            # Rotation locks are valid only when the constraint has a *RIGID
            # BODY MPC (the reference node then exposes DOFs 4-6).
            if bc.id in bc_rigid_ref:
                if bc.fix_rx:
                    dof_writes.append((4, bc.rx_value))
                if bc.fix_ry:
                    dof_writes.append((5, bc.ry_value))
                if bc.fix_rz:
                    dof_writes.append((6, bc.rz_value))
            if not dof_writes:
                continue
            f.write("*BOUNDARY\n")
            for target in targets:
                for dof, value in dof_writes:
                    f.write(f"{target}, {dof}, {dof}, {value:.9e}\n")

        # Loads: skipped for modal analysis (eigenfrequencies are load-independent).
        # Distributed force on a node set (uniform per-node), point force at the
        # face centroid, pressure on surfaces, and centrifugal body load all live
        # here.
        if analysis_kind == "modal":
            f.write("*NODE FILE\nU\n")
            f.write("*END STEP\n")
            return path
        for bc in boundary_conditions:
            if isinstance(bc, ForceLoad):
                if bc.target_mode == "point":
                    # User picked a specific point on the face; we stored the
                    # snapped mesh node in target_node_ids. Fall back to the
                    # face-centroid-closest node only if no explicit target was
                    # set (legacy behaviour for "point" without picker).
                    if bc.target_node_ids:
                        target_node_0based = int(bc.target_node_ids[0])
                    else:
                        face_nodes = _gather_face_nodes(mesh, bc.face_ids)
                        if len(face_nodes) == 0:
                            continue
                        coords = mesh.nodes[face_nodes]
                        centroid = coords.mean(axis=0)
                        distances = np.linalg.norm(coords - centroid, axis=1)
                        target_node_0based = int(face_nodes[np.argmin(distances)])
                    target = str(target_node_0based + 1)   # 1-based
                    f.write("*CLOAD\n")
                    if abs(bc.fx) > 0:
                        f.write(f"{target}, 1, {bc.fx:.9e}\n")
                    if abs(bc.fy) > 0:
                        f.write(f"{target}, 2, {bc.fy:.9e}\n")
                    if abs(bc.fz) > 0:
                        f.write(f"{target}, 3, {bc.fz:.9e}\n")
                else:
                    # Distributed face-mode force load. The lumping mode
                    # decides how the total F is split among face nodes.
                    if getattr(bc, "lumping_mode", "consistent") == "consistent":
                        per_node = _consistent_face_lumping(
                            mesh, bc.face_ids, (bc.fx, bc.fy, bc.fz)
                        )
                        if not per_node:
                            continue
                        f.write("*CLOAD\n")
                        # Emit one line per (node, dof, force_component)
                        for node_0based, (fxn, fyn, fzn) in per_node.items():
                            nid = node_0based + 1   # 1-based
                            if abs(fxn) > 0:
                                f.write(f"{nid}, 1, {fxn:.9e}\n")
                            if abs(fyn) > 0:
                                f.write(f"{nid}, 2, {fyn:.9e}\n")
                            if abs(fzn) > 0:
                                f.write(f"{nid}, 3, {fzn:.9e}\n")
                        continue
                    # Legacy "equal_share" path (v1–v1.6 default).
                    nset = bc_nset_names.get(bc.id)
                    if nset is None:
                        continue
                    face_nodes = _gather_face_nodes(mesh, bc.face_ids)
                    n_nodes = len(face_nodes)
                    if n_nodes == 0:
                        continue
                    fx_per = bc.fx / n_nodes
                    fy_per = bc.fy / n_nodes
                    fz_per = bc.fz / n_nodes
                    f.write("*CLOAD\n")
                    if abs(fx_per) > 0:
                        f.write(f"{nset}, 1, {fx_per:.9e}\n")
                    if abs(fy_per) > 0:
                        f.write(f"{nset}, 2, {fy_per:.9e}\n")
                    if abs(fz_per) > 0:
                        f.write(f"{nset}, 3, {fz_per:.9e}\n")
            if isinstance(bc, PressureLoad):
                sname = bc_surf_names.get(bc.id)
                if sname is None:
                    continue
                f.write("*DLOAD\n")
                f.write(f"{sname}, P, {bc.pressure:.9e}\n")
            if isinstance(bc, RotationLoad):
                # Centrifugal body load. CalculiX *DLOAD with TYPE=CENTRIF wants
                # ω² (rad²/s²) followed by a point and unit vector defining the axis.
                ox, oy, oz = bc.axis_origin_m
                dx, dy, dz = bc.axis_direction
                # Re-normalize the direction in case the user typed it loose
                norm = (dx * dx + dy * dy + dz * dz) ** 0.5 or 1.0
                dx, dy, dz = dx / norm, dy / norm, dz / norm
                omega_sq = bc.omega_rad_s ** 2
                f.write("*DLOAD\n")
                f.write(
                    f"BODY, CENTRIF, {omega_sq:.9e}, "
                    f"{ox:.9e}, {oy:.9e}, {oz:.9e}, "
                    f"{dx:.9e}, {dy:.9e}, {dz:.9e}\n"
                )
            if isinstance(bc, GravityLoad):
                # Gravitational body load. CalculiX *DLOAD TYPE=GRAV uses the
                # material density and applies ρ·g·dir per element automatically.
                dx, dy, dz = bc.direction
                norm = (dx * dx + dy * dy + dz * dz) ** 0.5 or 1.0
                dx, dy, dz = dx / norm, dy / norm, dz / norm
                f.write("*DLOAD\n")
                f.write(
                    f"BODY, GRAV, {bc.magnitude_m_s2:.9e}, "
                    f"{dx:.9e}, {dy:.9e}, {dz:.9e}\n"
                )

        # Output requests
        f.write("*NODE FILE\nU, RF\n")
        f.write("*EL FILE\nS\n")
        f.write("*END STEP\n")

    return path
