"""Linear static analysis orchestrator.

Composes: mesh + material + BCs → CalculiX `.inp` → `ccx` subprocess → `.frd`
→ `StaticResult` (displacement + stress + von Mises).

Designed so the heavy work happens in a worker thread; this function itself is
synchronous. The MainWindow runs it via QThread in the UI.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from femas.materials.isotropic import IsotropicMaterial
from femas.mesh.mesh_data import MeshData
from femas.physics.boundary import BoundaryCondition
from femas.solvers.backend import StaticResult
from femas.solvers.calculix.frd_reader import read_frd
from femas.solvers.calculix.inp_writer import write_inp
from femas.solvers.calculix.runner import CalculixRunner


def run_linear_static(
    *,
    mesh: MeshData,
    material: IsotropicMaterial,
    boundary_conditions: list[BoundaryCondition],
    work_dir: str | Path | None = None,
    job_name: str = "static",
    keep_files: bool = False,
    runner: CalculixRunner | None = None,
    solver_method: str = "direct",
) -> StaticResult:
    """Run a linear static analysis end-to-end and return the result fields.

    Parameters
    ----------
    mesh, material, boundary_conditions :
        The analysis model.
    work_dir : Path | None
        Where to write `.inp`, `.frd`, etc. Default = a fresh temp dir.
    job_name : str
        Name of the .inp / .frd files (no extension).
    keep_files : bool
        If True and `work_dir` is None, the temp dir survives the call (for debugging).
    runner : CalculixRunner | None
        Pre-built runner; if None, one is constructed (which probes PATH for `ccx`).
    """
    if work_dir is None:
        work_dir_path = Path(tempfile.mkdtemp(prefix="femas_static_"))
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
        solver_method=solver_method,
    )

    runner = runner or CalculixRunner()
    cresult = runner.run(inp_path, cwd=work_dir_path)

    static = read_frd(cresult.frd_path, n_nodes=mesh.num_nodes)

    if not keep_files and work_dir is None:
        # Best-effort cleanup
        import shutil
        shutil.rmtree(work_dir_path, ignore_errors=True)

    return static
