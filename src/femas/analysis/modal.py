"""Modal (eigenfrequency) analysis orchestrator.

Runs CalculiX *FREQUENCY on the project's BCs (loads ignored) and returns a
ModalResult with N eigenfrequencies and matched mode shapes.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from femas.materials.isotropic import IsotropicMaterial
from femas.mesh.mesh_data import MeshData
from femas.physics.boundary import BoundaryCondition
from femas.solvers.backend import ModalResult
from femas.solvers.calculix.frd_reader import read_frd_modal
from femas.solvers.calculix.inp_writer import write_inp
from femas.solvers.calculix.runner import CalculixRunner


def run_modal(
    *,
    mesh: MeshData,
    material: IsotropicMaterial,
    boundary_conditions: list[BoundaryCondition],
    n_modes: int = 6,
    work_dir: str | Path | None = None,
    job_name: str = "modal",
    keep_files: bool = False,
    runner: CalculixRunner | None = None,
) -> ModalResult:
    """Eigenfrequency analysis. Returns the first `n_modes` natural frequencies
    (Hz) plus matched mode shapes (per-node 3D displacement)."""
    if work_dir is None:
        work_dir_path = Path(tempfile.mkdtemp(prefix="femas_modal_"))
    else:
        work_dir_path = Path(work_dir)
        work_dir_path.mkdir(parents=True, exist_ok=True)

    inp_path = work_dir_path / f"{job_name}.inp"
    write_inp(
        inp_path,
        mesh=mesh,
        material=material,
        boundary_conditions=boundary_conditions,
        analysis_name=job_name,
        analysis_kind="modal",
        n_modes=n_modes,
    )

    runner = runner or CalculixRunner()
    cresult = runner.run(inp_path, cwd=work_dir_path)

    modal = read_frd_modal(cresult.frd_path, n_nodes=mesh.num_nodes)

    if not keep_files and work_dir is None:
        shutil.rmtree(work_dir_path, ignore_errors=True)

    return modal
