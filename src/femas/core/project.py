"""Project document model.

Top-level container for a FEM session: parts, materials, load cases, results.
All units are SI internally (m, kg, s, K, Pa, N) — the UI converts at the boundary.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4


def _new_id() -> str:
    return uuid4().hex[:12]


@dataclass
class Part:
    """A CAD part imported into the project.

    Heavy data (B-rep, mesh, results) is held by reference here and serialized
    into separate binary blobs by `persistence.py`.
    """

    id: str = field(default_factory=_new_id)
    name: str = "Part"
    source_path: str = ""              # original STEP path, for reference
    material_id: str | None = None     # FK into Project.materials
    mesh_id: str | None = None         # FK into Project.meshes (if meshed)


@dataclass
class LoadCase:
    """A single analysis configuration: which part, BCs, what to solve for, and the
    operating environment (temperature, etc.) under which fatigue/creep evaluators run.
    """

    id: str = field(default_factory=_new_id)
    name: str = "LoadCase"
    part_id: str = ""
    bc_ids: list[str] = field(default_factory=list)
    analysis_kind: str = "linear_static"
    # Operating temperature in Kelvin. Read directly by creep evaluation;
    # optionally consumed by S-N as an empirical strength knock-down.
    temperature_K: float | None = None


@dataclass
class Project:
    """The top-level document. Owns everything addressable by ID."""

    name: str = "Untitled"
    parts: dict[str, Part] = field(default_factory=dict)
    materials: dict[str, Any] = field(default_factory=dict)       # filled by materials module
    boundary_conditions: dict[str, Any] = field(default_factory=dict)  # filled by physics module
    load_cases: dict[str, LoadCase] = field(default_factory=dict)
    results: dict[str, Any] = field(default_factory=dict)         # keyed by load_case_id

    # Heavy blobs are stored on disk by persistence; in-memory references hold dicts of arrays.
    meshes: dict[str, Any] = field(default_factory=dict)
    breps: dict[str, Any] = field(default_factory=dict)

    file_path: Path | None = None     # set after first save / on load

    def add_part(self, part: Part) -> str:
        self.parts[part.id] = part
        return part.id

    def add_load_case(self, lc: LoadCase) -> str:
        self.load_cases[lc.id] = lc
        return lc.id

    def part_for(self, load_case_id: str) -> Part | None:
        lc = self.load_cases.get(load_case_id)
        if lc is None:
            return None
        return self.parts.get(lc.part_id)
