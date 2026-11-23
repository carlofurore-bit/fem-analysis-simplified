"""Subprocess-based CalculiX runner.

Calls `ccx <jobname>` (without the .inp extension; CalculiX appends it) and
captures stdout. Returns paths to the produced .frd / .dat files.

CalculiX must be on PATH or its location supplied via `CalculixRunner(executable=...)`.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass
class CalculixResult:
    return_code: int
    stdout: str
    stderr: str
    frd_path: Path
    dat_path: Path | None = None


class CalculixNotFound(RuntimeError):
    pass


def _interpret_exit_code(rc: int, stdout: str) -> str:
    """Translate the most common CalculiX exit codes into a likely-cause message."""
    if rc == 3221225477 or rc == -1073741819:   # 0xC0000005 — Windows access violation
        return (
            "the solver crashed (Windows access violation). On large meshes this "
            "is usually one of:\n"
            "  • the model is under-constrained — too few displacement constraints "
            "to remove the 6 rigid-body modes (translation + rotation about each axis). "
            "If you only fixed a single point with all 3 DOFs, the rotation modes are "
            "still free; CalculiX cannot factor a rank-deficient stiffness matrix at scale. "
            "Add a 'whole face' constraint, or pin two more points to lock rotation.\n"
            "  • out of memory — CalculiX's direct solver is RAM-bound. Try a coarser "
            "mesh (Mesh → Generate Mesh, larger element edge size).\n"
            "  • numerical singularity from a zero-stiffness material or a disconnected "
            "element set."
        )
    if rc == 201:
        return "convergence failure (nonlinear step). Reduce load increment or check material."
    if "*ERROR" in stdout:
        first_err = stdout[stdout.find("*ERROR"):][:400]
        return f"CalculiX printed an error:\n{first_err}"
    return "unknown CalculiX failure — see the stdout tail below for clues."


def _project_root() -> Path:
    """Find the project root by walking up from this file until pyproject.toml appears."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").exists():
            return parent
    return here.parent


def _probe_bundled_ccx() -> str | None:
    """Look for ``.tools/CalculiX-*/bin/ccx.exe`` (or ``ccx``).

    Searches in two places:

    1. **PyInstaller-frozen mode**: when ``sys.frozen`` is set, ``.tools`` lives
       next to the executable (PyInstaller copied it from the source tree via
       the spec's ``datas``). We probe ``Path(sys.executable).parent``.
    2. **Source-checkout mode**: walk up from this file until ``pyproject.toml``
       appears, then look for ``.tools`` there.
    """
    search_roots: list[Path] = []
    if getattr(sys, "frozen", False):
        search_roots.append(Path(sys.executable).resolve().parent)
        # PyInstaller's _MEIPASS for one-file builds (data files are extracted here)
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            search_roots.append(Path(meipass))
    search_roots.append(_project_root())

    for root in search_roots:
        tools = root / ".tools"
        if not tools.exists():
            continue
        # Pick the highest-versioned CalculiX-* dir
        candidates = sorted(tools.glob("CalculiX-*"), reverse=True)
        for d in candidates:
            for name in ("ccx.exe", "ccx_MT.exe", "ccx"):
                p = d / "bin" / name
                if p.exists():
                    return str(p)
    return None


def find_calculix(explicit: str | None = None) -> str:
    """Locate the CalculiX executable. Returns the path or raises CalculixNotFound.

    Lookup order: explicit argument → CALCULIX_EXE / CCX_EXE env vars → PATH →
    bundled binary in `.tools/CalculiX-*/bin/`.
    """
    if explicit:
        path = shutil.which(explicit) or (explicit if Path(explicit).exists() else None)
        if path:
            return path
    env = os.environ.get("CALCULIX_EXE") or os.environ.get("CCX_EXE")
    if env:
        path = shutil.which(env) or (env if Path(env).exists() else None)
        if path:
            return path
    for c in ("ccx", "ccx_2.23", "ccx_2.22", "ccx_2.21", "ccx_2.20",
              "ccx.exe", "ccx_2.23.exe", "ccx_2.22.exe", "ccx_2.21.exe", "ccx_2.20.exe"):
        path = shutil.which(c)
        if path:
            return path
    bundled = _probe_bundled_ccx()
    if bundled:
        return bundled
    raise CalculixNotFound(
        "CalculiX (`ccx`) not found. Install from "
        "https://github.com/calculix/CalculiX-Windows/tree/master/releases "
        "(Windows: extract to `.tools/` next to pyproject.toml) or your system package "
        "manager (Linux/macOS), then add to PATH or set the CALCULIX_EXE environment variable."
    )


class CalculixRunner:
    """Run CalculiX as a subprocess on a given `.inp` file."""

    def __init__(self, executable: str | None = None) -> None:
        self.executable = find_calculix(executable)

    def run(self, inp_path: str | Path, *, cwd: str | Path | None = None,
            timeout_s: float | None = None) -> CalculixResult:
        inp_path = Path(inp_path)
        if not inp_path.exists():
            raise FileNotFoundError(inp_path)

        job_dir = Path(cwd) if cwd else inp_path.parent
        # CalculiX takes the jobname WITHOUT extension; expects <name>.inp in cwd.
        jobname = inp_path.stem
        # Make sure the .inp is in the job_dir (copy if needed)
        target_inp = job_dir / f"{jobname}.inp"
        if target_inp.resolve() != inp_path.resolve():
            target_inp.write_bytes(inp_path.read_bytes())

        proc = subprocess.run(
            [self.executable, jobname],
            cwd=str(job_dir),
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )

        frd = job_dir / f"{jobname}.frd"
        dat = job_dir / f"{jobname}.dat"
        if proc.returncode != 0 or not frd.exists():
            tail = proc.stdout[-2000:] if proc.stdout else ""
            hint = _interpret_exit_code(proc.returncode, proc.stdout or "")
            raise RuntimeError(
                f"CalculiX failed (exit {proc.returncode}).\n"
                f"\nLikely cause: {hint}\n"
                f"\nTail of stdout:\n{tail}"
            )

        return CalculixResult(
            return_code=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
            frd_path=frd,
            dat_path=dat if dat.exists() else None,
        )
