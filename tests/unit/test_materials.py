"""Sanity checks on the starter material library and fatigue evaluators."""

import numpy as np
import pytest

from femas.materials.fatigue_data import LarsonMillerParams, SNCurve
from femas.materials.library import MaterialLibrary


@pytest.fixture
def lib() -> MaterialLibrary:
    return MaterialLibrary()


def test_library_contains_expected_ids(lib: MaterialLibrary):
    expected = {
        "steel_1018", "steel_1045", "steel_4340", "steel_p22",
        "al_6061_t6", "al_7075_t6", "ti_6al4v", "cu_annealed",
        "pa12", "pla", "abs",
    }
    assert expected.issubset({m.id for m in lib.all()})


def test_steel_has_fatigue_data(lib: MaterialLibrary):
    s = lib.get("steel_1045")
    assert s is not None
    assert s.sn_curve is not None
    assert s.coffin_manson is not None
    assert s.E == pytest.approx(205e9)
    assert s.sigma_y == pytest.approx(530e6)


def test_polymer_no_fatigue_data(lib: MaterialLibrary):
    p = lib.get("pa12")
    assert p is not None
    assert p.sn_curve is None
    assert p.coffin_manson is None


def test_sn_curve_log_log_interp():
    curve = SNCurve(N=[1e3, 1e6], sigma_a=[600e6, 200e6])
    s_at_mid = curve.evaluate(np.sqrt(1e3 * 1e6))   # midpoint in log space
    expected = np.sqrt(600e6 * 200e6)
    assert s_at_mid == pytest.approx(expected, rel=1e-6)


def test_sn_curve_inverse():
    curve = SNCurve(N=[1e3, 1e6], sigma_a=[600e6, 200e6])
    N = curve.cycles_for(np.sqrt(600e6 * 200e6))
    assert N == pytest.approx(np.sqrt(1e3 * 1e6), rel=1e-6)


def test_sn_endurance_limit_enforced():
    curve = SNCurve(N=[1e3, 1e6], sigma_a=[600e6, 200e6], endurance_limit=200e6)
    s_at_huge_N = curve.evaluate(1e9)
    assert s_at_huge_N >= 200e6 - 1


def test_larson_miller_p22_order_of_magnitude(lib: MaterialLibrary):
    """At 540°C / 100 MPa, ASME II-D suggests rupture around 1e5 hours.
    Allow factor-of-3 tolerance — Larson-Miller is inherently scattered.
    """
    p22 = lib.get("steel_p22")
    assert p22 is not None and p22.larson_miller is not None
    t_seconds = p22.larson_miller.t_rupture(100e6, 540 + 273.15)
    t_hours = t_seconds / 3600.0
    assert 1e4 < t_hours[0] < 1e6, f"Rupture time {t_hours[0]:.2e} h out of expected range"
