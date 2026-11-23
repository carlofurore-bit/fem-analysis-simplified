"""Save / load `.femas` files.

A `.femas` file is a zip with:
- `manifest.json`: project structure (parts, materials, BCs, load cases) — light data only.
- `meshes/<id>.npz`: numpy-archived mesh blobs (nodes, elements, surface tags).
- `breps/<id>.step`: STEP re-export of each loaded part for round-trip reproducibility.
- `results/<id>.npz`: numpy-archived result fields (displacement, stress, etc.).

Heavy data is kept out of the manifest so the JSON stays human-readable.
"""

from __future__ import annotations

import io
import json
import zipfile
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np

from femas.core.project import LoadCase, Part, Project
from femas.materials.fatigue_data import (
    CoffinMansonParams,
    LarsonMillerParams,
    NortonParams,
    SNCurve,
)
from femas.materials.isotropic import IsotropicMaterial
from femas.physics.boundary import (
    DisplacementConstraint,
    FixedSupport,
    ForceLoad,
    PrescribedDisplacement,
    PressureLoad,
)

MANIFEST_NAME = "manifest.json"

# Discriminator → BC class
_BC_KIND_MAP = {
    "displacement": DisplacementConstraint,
    "fixed": FixedSupport,                                   # legacy → DC via shim
    "prescribed_displacement": PrescribedDisplacement,       # legacy → DC via shim
    "force": ForceLoad,
    "pressure": PressureLoad,
}


def _to_jsonable(obj: Any) -> Any:
    if is_dataclass(obj):
        return asdict(obj)
    if isinstance(obj, dict):
        return {k: _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    return obj


def _material_from_dict(d: dict) -> IsotropicMaterial:
    """Reconstruct a material with its nested fatigue dataclasses."""
    sn = d.get("sn_curve")
    cm = d.get("coffin_manson")
    no = d.get("norton")
    lm = d.get("larson_miller")
    return IsotropicMaterial(
        id=d.get("id", ""),
        name=d.get("name", ""),
        category=d.get("category", ""),
        E=d.get("E", 0.0),
        nu=d.get("nu", 0.0),
        rho=d.get("rho", 0.0),
        sigma_y=d.get("sigma_y"),
        sigma_u=d.get("sigma_u"),
        alpha=d.get("alpha"),
        k_thermal=d.get("k_thermal"),
        cp=d.get("cp"),
        sn_curve=SNCurve(**sn) if sn else None,
        coffin_manson=CoffinMansonParams(**cm) if cm else None,
        norton=NortonParams(**no) if no else None,
        larson_miller=LarsonMillerParams(**lm) if lm else None,
        notes=d.get("notes", ""),
    )


def _bc_from_dict(d: dict):
    """Reconstruct a BC from its serialized dict.

    Handles both the v1 schema (with `FixedSupport` / `PrescribedDisplacement`
    as separate kinds) and the v1.5 schema (`displacement` with per-DOF flags).
    Unknown keys for the target class are dropped silently so old saves don't
    crash on the new dataclass signature.
    """
    kind = d.get("kind", "displacement")
    cls_or_factory = _BC_KIND_MAP.get(kind, DisplacementConstraint)
    # The shim factories use keyword-only arguments — match their signatures by
    # filtering the dict to the keys they accept. The dataclass constructor for
    # DisplacementConstraint is permissive (TypeError on unknown keys), so we
    # filter on init field names there.
    if cls_or_factory is DisplacementConstraint:
        allowed = {f for f in DisplacementConstraint.__dataclass_fields__}
        kwargs = {k: v for k, v in d.items() if k in allowed}
        return DisplacementConstraint(**kwargs)
    if cls_or_factory in (FixedSupport, PrescribedDisplacement):
        # The shim accepts: id, name, part_id, face_ids, kind, target_mode,
        # target_node_ids, plus ux/uy/uz for PrescribedDisplacement.
        passthrough = {"id", "name", "part_id", "face_ids", "kind",
                       "target_mode", "target_node_ids", "ux", "uy", "uz"}
        kwargs = {k: v for k, v in d.items() if k in passthrough}
        return cls_or_factory(**kwargs)
    # ForceLoad / PressureLoad — plain dataclasses
    allowed = {f for f in cls_or_factory.__dataclass_fields__}
    kwargs = {k: v for k, v in d.items() if k in allowed}
    return cls_or_factory(**kwargs)


def save(project: Project, path: str | Path) -> Path:
    path = Path(path)
    manifest = {
        "version": 1,
        "name": project.name,
        "parts": _to_jsonable(project.parts),
        "materials": _to_jsonable(project.materials),
        "boundary_conditions": _to_jsonable(project.boundary_conditions),
        "load_cases": _to_jsonable(project.load_cases),
        "mesh_ids": list(project.meshes.keys()),
        "brep_ids": list(project.breps.keys()),
        "result_ids": list(project.results.keys()),
        # Persist unit metadata for each BRep so we can restore it on load
        "brep_units": {bid: getattr(b, "unit_to_m", 1e-3) for bid, b in project.breps.items()},
    }

    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(MANIFEST_NAME, json.dumps(manifest, indent=2))

        for mid, mesh in project.meshes.items():
            buf = io.BytesIO()
            np.savez_compressed(buf, **{k: v for k, v in mesh.items() if isinstance(v, np.ndarray)})
            zf.writestr(f"meshes/{mid}.npz", buf.getvalue())

        for bid, brep_obj in project.breps.items():
            if isinstance(brep_obj, bytes):
                data = brep_obj
            elif hasattr(brep_obj, "to_step_bytes"):
                data = brep_obj.to_step_bytes()
            else:
                data = Path(brep_obj).read_bytes()
            zf.writestr(f"breps/{bid}.step", data)

        for rid, result in project.results.items():
            buf = io.BytesIO()
            np.savez_compressed(
                buf, **{k: v for k, v in result.items() if isinstance(v, np.ndarray)}
            )
            zf.writestr(f"results/{rid}.npz", buf.getvalue())

    project.file_path = path
    return path


def load(path: str | Path) -> Project:
    path = Path(path)
    project = Project()

    with zipfile.ZipFile(path, "r") as zf:
        manifest = json.loads(zf.read(MANIFEST_NAME))
        project.name = manifest.get("name", "Untitled")

        for pid, pdict in manifest.get("parts", {}).items():
            project.parts[pid] = Part(**pdict)
        for lid, ldict in manifest.get("load_cases", {}).items():
            project.load_cases[lid] = LoadCase(**ldict)

        for mid, mdict in manifest.get("materials", {}).items():
            try:
                project.materials[mid] = _material_from_dict(mdict)
            except Exception:
                project.materials[mid] = mdict   # fall back to raw dict

        for bid, bdict in manifest.get("boundary_conditions", {}).items():
            try:
                project.boundary_conditions[bid] = _bc_from_dict(bdict)
            except Exception:
                project.boundary_conditions[bid] = bdict

        for mid in manifest.get("mesh_ids", []):
            with zf.open(f"meshes/{mid}.npz") as f:
                arr = np.load(io.BytesIO(f.read()))
                project.meshes[mid] = {k: arr[k] for k in arr.files}

        brep_units = manifest.get("brep_units", {})
        for bid in manifest.get("brep_ids", []):
            with zf.open(f"breps/{bid}.step") as f:
                step_bytes = f.read()
            try:
                from femas.cad.brep import BRep
                project.breps[bid] = BRep.from_step_bytes(
                    step_bytes, unit_to_m=brep_units.get(bid, 1e-3)
                )
            except Exception:
                project.breps[bid] = step_bytes  # raw bytes if OCP unavailable

        for rid in manifest.get("result_ids", []):
            with zf.open(f"results/{rid}.npz") as f:
                arr = np.load(io.BytesIO(f.read()))
                project.results[rid] = {k: arr[k] for k in arr.files}

    project.file_path = path
    return project
