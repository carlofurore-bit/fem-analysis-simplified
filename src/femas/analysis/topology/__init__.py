"""Topology optimization (SIMP)."""

from femas.analysis.topology.assembler import (
    TetAssembly,
    apply_dirichlet,
    assemble_K,
    precompute_assembly,
)
from femas.analysis.topology.filters import HelmholtzFilter, build_helmholtz_filter
from femas.analysis.topology.preserve import PreserveRegion, compute_design_mask
from femas.analysis.topology.simp import SimpInputs, SimpResult, run_simp

__all__ = [
    "TetAssembly",
    "apply_dirichlet",
    "assemble_K",
    "precompute_assembly",
    "HelmholtzFilter",
    "build_helmholtz_filter",
    "PreserveRegion",
    "compute_design_mask",
    "SimpInputs",
    "SimpResult",
    "run_simp",
    "project_bcs_to_simp_inputs",
]


def project_bcs_to_simp_inputs(boundary_conditions, mesh):
    """Translate the project's BoundaryConditions into the
    (fixed_dofs, fixed_values, forces) tuple that the SIMP solver consumes.

    Translation rules (v1):
    - DisplacementConstraint → 0-based DOF indices for each fix_u* DOF on each
      target node. Rotation locks (fix_rx/y/z) are *approximated* in SIMP by
      treating the constraint as locking translation on every face node — the
      MPC machinery isn't in the SIMP assembler. For final stress verification
      use the CalculiX path which honours *RIGID BODY exactly.
    - ForceLoad with target_mode="point": entire force on the picked node.
    - ForceLoad with target_mode="face": force divided uniformly across
      every node on the face.
    - PressureLoad: not yet supported in topology v1; ignored.
    """
    import numpy as np

    from femas.physics.boundary import DisplacementConstraint, ForceLoad

    n_dof = mesh.nodes.shape[0] * 3
    F = np.zeros(n_dof, dtype=np.float64)
    fixed_dofs: list[int] = []
    fixed_values: list[float] = []

    def _gather_face_nodes(face_ids):
        rows = []
        for fid in face_ids:
            grp = mesh.surface_groups.get(fid)
            if grp is None:
                continue
            rows.append(grp[:, :3].ravel())
        if not rows:
            return np.zeros(0, dtype=np.int64)
        return np.unique(np.concatenate(rows))

    for bc in boundary_conditions:
        if isinstance(bc, DisplacementConstraint):
            if bc.target_mode == "point" and bc.target_node_ids:
                target_nodes = np.asarray(bc.target_node_ids, dtype=np.int64)
            else:
                target_nodes = _gather_face_nodes(bc.face_ids)
            tx = bc.fix_ux or bc.has_rotation_lock
            ty = bc.fix_uy or bc.has_rotation_lock
            tz = bc.fix_uz or bc.has_rotation_lock
            for n in target_nodes:
                if tx:
                    fixed_dofs.append(int(3 * n + 0))
                    fixed_values.append(0.0 if bc.has_rotation_lock else float(bc.ux_value))
                if ty:
                    fixed_dofs.append(int(3 * n + 1))
                    fixed_values.append(0.0 if bc.has_rotation_lock else float(bc.uy_value))
                if tz:
                    fixed_dofs.append(int(3 * n + 2))
                    fixed_values.append(0.0 if bc.has_rotation_lock else float(bc.uz_value))
        elif isinstance(bc, ForceLoad):
            if bc.target_mode == "point" and bc.target_node_ids:
                n = int(bc.target_node_ids[0])
                F[3 * n + 0] += bc.fx
                F[3 * n + 1] += bc.fy
                F[3 * n + 2] += bc.fz
            else:
                target_nodes = _gather_face_nodes(bc.face_ids)
                if len(target_nodes) > 0:
                    per = 1.0 / float(len(target_nodes))
                    for n in target_nodes:
                        F[3 * n + 0] += bc.fx * per
                        F[3 * n + 1] += bc.fy * per
                        F[3 * n + 2] += bc.fz * per
    if fixed_dofs:
        seen: dict[int, float] = {}
        for d, v in zip(fixed_dofs, fixed_values):
            seen[int(d)] = float(v)
        fixed_dofs_arr = np.array(sorted(seen.keys()), dtype=np.int64)
        fixed_values_arr = np.array([seen[d] for d in fixed_dofs_arr], dtype=np.float64)
    else:
        fixed_dofs_arr = np.zeros(0, dtype=np.int64)
        fixed_values_arr = np.zeros(0, dtype=np.float64)

    return fixed_dofs_arr, fixed_values_arr, F
