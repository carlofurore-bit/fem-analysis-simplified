"""FRD parser regression tests.

The CalculiX `.frd` format uses Fortran `1pe12.5e3` — values run together with
no separator when they're negative, and node ids butt up against the first
value when it's positive. The parser must:
  1) Treat the exponent as exactly 3 signed digits (else `E-0041.76405E-007`
     parses as one number rather than two).
  2) Match exactly one digit before the decimal (else `61.42391E-004`, where
     `6` is the node id, parses as a single value 6.14e-003).

This test pins both behaviours.
"""

import io
from pathlib import Path

import numpy as np
import pytest

from femas.solvers.calculix.frd_reader import _parse_data_line, read_frd


def test_parse_negative_then_positive_concatenated():
    line = " -1         5-1.42391E-0041.76405E-007-1.90606E-003"
    nid, vals = _parse_data_line(line)
    assert nid == 5
    assert len(vals) == 3
    assert vals[0] == pytest.approx(-1.42391e-4)
    assert vals[1] == pytest.approx(1.76405e-7)
    assert vals[2] == pytest.approx(-1.90606e-3)


def test_parse_positive_value_after_node_id():
    line = " -1         61.42391E-004-1.86328E-007-1.90606E-003"
    nid, vals = _parse_data_line(line)
    assert nid == 6
    assert vals == pytest.approx([1.42391e-4, -1.86328e-7, -1.90606e-3])


def test_parse_all_zeros():
    line = " -1         10.00000E+0000.00000E+0000.00000E+000"
    nid, vals = _parse_data_line(line)
    assert nid == 1
    assert vals == [0.0, 0.0, 0.0]


def test_read_synthetic_frd(tmp_path: Path):
    """End-to-end: write a tiny synthetic FRD with known DISP + STRESS, parse it back."""
    frd = tmp_path / "tiny.frd"
    text = """    1C
    2C                             3                                     1
 -1         10.00000E+0000.00000E+0000.00000E+000
 -1         21.00000E-0010.00000E+0000.00000E+000
 -1         30.00000E+0001.00000E-0010.00000E+000
 -3
 100CL  101 1.000000000           3                     0    1           1
 -4  DISP        4    1
 -5  D1          1    2    1    0
 -5  D2          1    2    2    0
 -5  D3          1    2    3    0
 -5  ALL         1    2    0    0    1ALL
 -1         10.00000E+0000.00000E+0000.00000E+000
 -1         21.00000E-0030.00000E+0000.00000E+000
 -1         30.00000E+0001.00000E-0030.00000E+000
 -3
 100CL  101 1.000000000           3                     0    1           1
 -4  STRESS      6    1
 -5  SXX         1    4    1    1
 -5  SYY         1    4    2    2
 -5  SZZ         1    4    3    3
 -5  SXY         1    4    1    2
 -5  SYZ         1    4    2    3
 -5  SZX         1    4    3    1
 -1         11.00000E+0080.00000E+0000.00000E+0000.00000E+0000.00000E+0000.00000E+000
 -1         20.00000E+0001.00000E+0080.00000E+0000.00000E+0000.00000E+0000.00000E+000
 -1         30.00000E+0000.00000E+0000.00000E+0001.00000E+0080.00000E+0000.00000E+000
 -3
 9999
"""
    frd.write_text(text, encoding="ascii")
    r = read_frd(frd, n_nodes=3)
    # Displacements
    assert r.displacement[0, 0] == pytest.approx(0.0)
    assert r.displacement[1, 0] == pytest.approx(1e-3)
    assert r.displacement[2, 1] == pytest.approx(1e-3)
    # Stresses: σxx=1e8 on node 1, σyy=1e8 on node 2, σxy=1e8 on node 3
    assert r.stress_tensor_nodal[0, 0] == pytest.approx(1e8)
    assert r.stress_tensor_nodal[1, 1] == pytest.approx(1e8)
    assert r.stress_tensor_nodal[2, 3] == pytest.approx(1e8)
    # Von Mises sanity — uniaxial 1e8 → vM = 1e8; pure shear σxy=1e8 → vM = sqrt(3)*1e8
    assert r.von_mises_nodal[0] == pytest.approx(1e8, rel=1e-6)
    assert r.von_mises_nodal[1] == pytest.approx(1e8, rel=1e-6)
    assert r.von_mises_nodal[2] == pytest.approx(np.sqrt(3) * 1e8, rel=1e-6)
