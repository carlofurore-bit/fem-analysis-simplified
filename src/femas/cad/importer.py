"""STEP file importer.

Reads a STEP file via OCP (cadquery-ocp) and returns a `BRep` plus a `Part`
attached to the project. Detects the file unit (mm vs m) from the STEP header.
"""

from __future__ import annotations

from pathlib import Path

from femas.cad.brep import BRep
from femas.core.project import Part, Project


def _detect_unit_to_m(path: str | Path) -> float:
    """Sniff the STEP header for length unit. STEP from SolidWorks/Fusion is
    typically millimetres; some authoring tools emit metres or inches.

    Returns the multiplier to convert into metres.
    """
    text = ""
    try:
        with open(path, encoding="latin-1", errors="ignore") as f:
            for _ in range(200):
                line = f.readline()
                if not line:
                    break
                text += line
                if "ENDSEC" in line and "DATA" not in text:
                    break
    except OSError:
        return 1e-3   # default mm

    upper = text.upper()
    if ".METRE." in upper or ".METER." in upper:
        return 1.0
    if ".INCH." in upper:
        return 0.0254
    # Default to mm — overwhelmingly common from SolidWorks / Fusion / Onshape.
    return 1e-3


def import_step(path: str | Path, project: Project) -> Part:
    """Read a STEP file, attach as a new Part on the project.

    Returns the created Part. Raises RuntimeError if OCP is unavailable or the
    file cannot be parsed.
    """
    try:
        from OCP.IFSelect import IFSelect_RetDone
        from OCP.STEPControl import STEPControl_Reader
    except ImportError as e:
        raise RuntimeError(
            "STEP import requires the `cadquery-ocp` package. "
            "Install with: pip install cadquery-ocp"
        ) from e

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)

    unit_to_m = _detect_unit_to_m(path)

    reader = STEPControl_Reader()
    status = reader.ReadFile(str(path))
    if status != IFSelect_RetDone:
        raise RuntimeError(f"STEP read failed for {path} (status {status})")

    n_roots = reader.TransferRoots()
    if n_roots == 0:
        raise RuntimeError(f"STEP file {path} contains no transferable roots")

    shape = reader.OneShape()
    brep = BRep(shape, unit_to_m=unit_to_m)

    part = Part(name=path.stem, source_path=str(path))
    project.breps[part.id] = brep
    project.add_part(part)
    return part
