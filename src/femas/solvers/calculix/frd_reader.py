"""Minimal CalculiX `.frd` parser.

Extracts displacement and stress fields per node. Sufficient for v1 linear-static
post-processing.

CalculiX writes the `.frd` in a Fortran fixed-width format that overflows when
values are negative — so e.g. `-1.42391E-004` runs straight into the next
column with no separator. Whitespace-splitting fails on those lines. We parse
each ` -1` data line by extracting all scientific-notation tokens with a regex
(robust to column-width issues) and reading the integer node id from whatever
text precedes the first scientific number.

Block structure (simplified):
    -4  DISP        4    1
    -5  D1 ...
    -5  D2 ...
    -5  D3 ...
    -5  ALL ...
    -1     <nodeid>     <ux>     <uy>     <uz>
    ...
    -3
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from femas.solvers.backend import HarmonicResult, ModalResult, StaticResult

# CalculiX FRD writes `1pe12.5e3`: exactly one digit before the decimal,
# 5 digits after, signed 3-digit exponent. Anchoring BOTH widths is essential:
#   - `\d{3}` on the exponent prevents eating the leading digit of the next value
#     (`-1.42391E-0041.76405E-007` → two numbers, not one)
#   - exactly ONE digit before the decimal (`-?\d\.`) prevents eating the
#     preceding integer node id (`61.42391E-004` should parse as id=6,
#     value=1.42391E-004 — not as a single value 6.14e-003)
_SCI_NUMBER = re.compile(r"-?\d\.\d{5}[eE][+-]\d{3}")


def _parse_data_line(line: str) -> tuple[int | None, list[float]]:
    """Parse a ` -1 <id> v1 v2 ...` data line. Returns (node_id, values)."""
    # Trim the trailing newline only; preserve internal layout
    body = line.rstrip()
    # The line starts with whitespace + '-1'; skip past that marker.
    # Use lstrip to find the marker, then slice past it.
    stripped = body.lstrip()
    if not stripped.startswith("-1"):
        return None, []
    after_marker = stripped[2:]   # everything after '-1'

    # Find scientific-notation values
    values = [float(m.group(0)) for m in _SCI_NUMBER.finditer(after_marker)]

    # The node id is the integer at the start, before the first sci number
    first = _SCI_NUMBER.search(after_marker)
    prefix = after_marker[: first.start()] if first else after_marker
    try:
        node_id = int(prefix.strip())
    except ValueError:
        return None, values
    return node_id, values


def _parse_blocks(lines: list[str]) -> dict[str, dict[int, list[float]]]:
    """Return {block_name -> {node_id -> [values...]}}."""
    by_block: dict[str, dict[int, list[float]]] = {}
    current: dict[int, list[float]] | None = None

    for raw in lines:
        stripped = raw.lstrip()
        if stripped.startswith("-4"):
            tokens = stripped.split()
            block_name = tokens[1] if len(tokens) > 1 else "?"
            current = by_block.setdefault(block_name, {})
        elif stripped.startswith("-1") and current is not None:
            node_id, values = _parse_data_line(raw)
            if node_id is not None:
                current[node_id] = values
        elif stripped.startswith("-3"):
            current = None

    return by_block


def read_frd(path: str | Path, n_nodes: int | None = None) -> StaticResult:
    """Read displacement and stress fields from a CalculiX `.frd` file."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    with open(path, encoding="latin-1") as f:
        lines = f.readlines()

    blocks = _parse_blocks(lines)

    if "DISP" not in blocks:
        raise RuntimeError(f"No DISP block in {path}")

    disp_block = blocks["DISP"]
    max_id = max(disp_block.keys()) if disp_block else 0
    if n_nodes is None:
        n_nodes = max_id

    displacement = np.zeros((n_nodes, 3), dtype=np.float64)
    for nid, vals in disp_block.items():
        if nid - 1 < n_nodes and len(vals) >= 3:
            displacement[nid - 1, 0] = vals[0]
            displacement[nid - 1, 1] = vals[1]
            displacement[nid - 1, 2] = vals[2]

    stress = None
    von_mises = np.zeros(n_nodes, dtype=np.float64)
    if "STRESS" in blocks:
        sblock = blocks["STRESS"]
        stress = np.zeros((n_nodes, 6), dtype=np.float64)
        for nid, vals in sblock.items():
            if nid - 1 < n_nodes and len(vals) >= 6:
                sxx, syy, szz, sxy, syz, szx = vals[:6]
                stress[nid - 1] = (sxx, syy, szz, sxy, syz, szx)
                vm2 = (
                    0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2)
                    + 3.0 * (sxy * sxy + syz * syz + szx * szx)
                )
                von_mises[nid - 1] = float(vm2 ** 0.5)

    return StaticResult(
        displacement=displacement,
        von_mises_nodal=von_mises,
        stress_tensor_nodal=stress,
    )


# ---------------------------------------------------------------------------
# Multi-step parser for *FREQUENCY (modal) and *STEADY STATE DYNAMICS output
# ---------------------------------------------------------------------------

def _parse_multi_step(lines: list[str]) -> list[dict]:
    """Walk the FRD and emit one record per result step.

    Each record is a dict with:
        step_value : float — the 100C "step value" field (mode frequency in Hz
                     for *FREQUENCY, excitation frequency in Hz for SSD)
        blocks     : dict[str, dict[int, list[float]]] — per-block node data

    The step header looks like ``100CL  101 1.000000000      24133 …`` where
    the third whitespace-separated field is the step value. Everything between
    that header and the next ``-3`` belongs to the step's result blocks.
    """
    steps: list[dict] = []
    current: dict | None = None
    current_block: dict[int, list[float]] | None = None

    for raw in lines:
        stripped = raw.lstrip()
        if stripped.startswith("100C"):
            # Step header. Tokens: ['100CL', step_no, step_value, n_nodes, ...]
            tokens = stripped.split()
            try:
                step_value = float(tokens[2])
            except (IndexError, ValueError):
                step_value = float(len(steps) + 1)
            current = {"step_value": step_value, "blocks": {}}
            steps.append(current)
            current_block = None
        elif stripped.startswith("-4") and current is not None:
            tokens = stripped.split()
            block_name = tokens[1] if len(tokens) > 1 else "?"
            current_block = current["blocks"].setdefault(block_name, {})
        elif stripped.startswith("-1") and current_block is not None:
            node_id, values = _parse_data_line(raw)
            if node_id is not None:
                current_block[node_id] = values
        elif stripped.startswith("-3"):
            current_block = None
    return steps


def read_frd_modal(path: str | Path, n_nodes: int) -> ModalResult:
    """Parse a multi-step `.frd` from *FREQUENCY into eigenfrequencies + mode shapes."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    with open(path, encoding="latin-1") as f:
        lines = f.readlines()

    steps = _parse_multi_step(lines)
    if not steps:
        raise RuntimeError(f"No result steps in {path}")

    freqs = np.array([s["step_value"] for s in steps], dtype=np.float64)
    shapes = np.zeros((len(steps), n_nodes, 3), dtype=np.float64)
    for i, s in enumerate(steps):
        disp_block = s["blocks"].get("DISP", {})
        for nid, vals in disp_block.items():
            if nid - 1 < n_nodes and len(vals) >= 3:
                shapes[i, nid - 1] = (vals[0], vals[1], vals[2])

    return ModalResult(frequencies_hz=freqs, mode_shapes=shapes)


def read_frd_harmonic(path: str | Path, n_nodes: int) -> HarmonicResult:
    """Parse a multi-step SSD `.frd` into complex displacement amplitudes.

    CalculiX writes Re and Im parts as separate steps (alternating) for SSD.
    We pair them into complex amplitudes per frequency.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    with open(path, encoding="latin-1") as f:
        lines = f.readlines()

    steps = _parse_multi_step(lines)
    if not steps:
        raise RuntimeError(f"No result steps in {path}")

    # SSD output pairs: each frequency has two steps (Re then Im) with the same
    # step_value. Group by step_value.
    by_freq: dict[float, list[dict[int, list[float]]]] = {}
    for s in steps:
        disp = s["blocks"].get("DISP", {})
        by_freq.setdefault(round(s["step_value"], 9), []).append(disp)

    freqs = np.array(sorted(by_freq.keys()), dtype=np.float64)
    out = np.zeros((len(freqs), n_nodes, 3), dtype=np.complex128)
    for i, fr in enumerate(freqs):
        pair = by_freq[fr]
        re_block = pair[0] if len(pair) >= 1 else {}
        im_block = pair[1] if len(pair) >= 2 else {}
        for nid, vals in re_block.items():
            if nid - 1 < n_nodes and len(vals) >= 3:
                out[i, nid - 1] += np.array(vals[:3], dtype=np.complex128)
        for nid, vals in im_block.items():
            if nid - 1 < n_nodes and len(vals) >= 3:
                out[i, nid - 1] += 1j * np.array(vals[:3], dtype=np.complex128)
    return HarmonicResult(frequencies_hz=freqs, displacement_complex=out)
